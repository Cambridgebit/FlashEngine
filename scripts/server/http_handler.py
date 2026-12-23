"""OpenAI 兼容 HTTP Handler；通过 srv 模块访问共享运行状态。"""

import scripts.openai_server as srv


class Handler(srv.BaseHTTPRequestHandler):

    server_version = "flashengine-openai/0.2"

    def setup(self):
        super().setup()
        self._box = {"n": 0}
        self.wfile = srv._CountingWriter(self.wfile, self._box)
        self._t0 = srv.time.perf_counter()
        self._n0 = 0
        self._status = 200
        self._rid = None
        self._headers_sent = False
        self._sse_started = False
        try:
            self.connection.settimeout(srv._socket_timeout)
        except OSError:
            pass

    def log_message(self, fmt, *args):
        pass    # 默认访问日志由 [HTTP] 行取代

    def send_response(self, code, message=None):
        self._status = code
        super().send_response(code, message)

    def end_headers(self):
        super().end_headers()
        self._headers_sent = True

    def _http_begin(self):
        self._t0 = srv.time.perf_counter()
        self._n0 = self._box["n"]
        self._status = 200
        self._rid = None

    def _http_end(self):
        dur_ms = (srv.time.perf_counter() - self._t0) * 1000
        nbytes = self._box["n"] - self._n0
        if self.command == "GET" and self.path.split("?", 1)[0] in srv._QUIET_HTTP_PATHS:
            with srv._gen_lock:
                srv._ui_polls += 1
            return
        srv._log("HTTP", f"{self._rid or '-'} {self.command} {self.path} {self._status} "
                     f"client={self.client_address[0]} {nbytes}B {dur_ms:.0f}ms")


    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def do_OPTIONS(self):
        self._http_begin()
        try:
            self.send_response(204)
            self._cors()
            self.end_headers()
        finally:
            self._http_end()


    def _json(self, obj, code=200):
        body = srv.json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._bytes(body, "application/json", code)

    def _write_sse(self, obj):
        """写一个 SSE 数据块（``data: <json>\\n\\n``）。"""
        payload = srv.json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.wfile.write(b"data: " + payload + b"\n\n")
        self.wfile.flush()

    def _bytes(self, body, content_type, code=200, headers=()):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in headers:
            self.send_header(key, value)
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message, code=500):
        kind = ("rate_limit_error" if code == 429 else
                "server_error" if code >= 500 else "invalid_request_error")
        self._json(
            {"error": {"message": message, "type": kind}}, code)

    def _reply_error(self, message, code=500):
        """头已发出后绝不重发 HTTP 状态行；SSE 已开始时只写错误事件。"""
        if self._sse_started:
            try:
                self._write_sse({"error": {
                    "message": message,
                    "type": "server_error" if code >= 500 else "invalid_request_error",
                }})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (OSError, ValueError):
                pass
            return
        if not self._headers_sent:
            self._error(message, code)

    def _read_body(self):
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("Content-Length is required")
        try:
            n = int(raw_len)
        except (TypeError, ValueError):
            raise ValueError("invalid Content-Length") from None
        if n < 0:
            raise ValueError("invalid Content-Length")
        if n > srv._max_body_bytes:
            raise OverflowError(
                f"request body too large: {n} bytes > {srv._max_body_bytes}")
        raw = self.rfile.read(n) if n else b""
        if len(raw) != n:
            raise ValueError("incomplete request body")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("request body must be valid UTF-8") from None
        self._raw_request_body = text
        return srv.json.loads(text)

    def _check_auth(self):
        if not srv._api_key:
            return True
        auth = self.headers.get("Authorization", "")
        return srv.hmac.compare_digest(
            auth.encode("utf-8", "surrogateescape"),
            f"Bearer {srv._api_key}".encode("utf-8"),
        )


    def do_GET(self):
        self._http_begin()
        try:
            path = srv.urlsplit(self.path).path
            # 健康/就绪探针不鉴权：托管脚本与编排系统要先能问「能不能接流量」，
            # 而且它们不返回任何请求数据。其余 /v1/* 仍按 --api-key 校验。
            if path in ("/healthy", "/healthz", "/health", "/v1/health"):
                ready = srv._is_ready()
                self._bytes(b"OK" if ready else b"NOT_READY", "text/plain",
                            200 if ready else 503)
                return
            if path in ("/ready", "/readyz"):
                ready = srv._is_ready()
                self._json({"status": "ok" if ready else "not_ready", "pid": srv.os.getpid(),
                            "service": srv.SERVICE_NAME, "version": srv.VERSION},
                           200 if ready else 503)
                return
            if ((path.startswith("/v1/") or path in ("/stats", "/models"))
                    and not self._check_auth()):
                self._error("invalid api key", 401)
                return
            if path == "/v1/runtime":
                if srv.engine is None:
                    self._error("engine is not ready", 503)
                    return
                with srv.engine_lock:
                    snapshot = srv.engine.runtime_snapshot()
                self._json(snapshot)
                return
            if srv._ui_enabled and path in ("/", "/index.html", "/ui", "/webui"):
                body = srv._webui_html()
                if body is None:
                    self._error("webui.html is missing next to scripts/openai_server.py", 404)
                    return
                self._bytes(body, "text/html; charset=utf-8",
                            headers=(("Cache-Control", "no-store"),))
                return
            if srv._ui_enabled and path in ("/v1/stats", "/stats"):
                self._json(srv._stats_json())
                return
            if path in ("/v1/models", "/models"):
                # 基座 + 每个已注册适配器各自是一个可选 model id（LoRA 容器语义）。
                data = [{
                    "id": srv._model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "flashengine",
                }]
                for name, _ in srv._lora_modules:
                    data.append({
                        "id": name,
                        "object": "model",
                        "created": 0,
                        "owned_by": "flashengine",
                        "parent": srv._model_name,
                    })
                self._json({"object": "list", "data": data})
                return
            if path in ("/metrics", "/v1/metrics"):
                self._bytes(srv._prometheus_metrics(),
                            "text/plain; version=0.0.4; charset=utf-8")
                return
            self._error(f"unknown path: {path}", 404)
        finally:
            self._http_end()

    def do_POST(self):
        self._http_begin()
        try:
            path = srv.urlsplit(self.path).path
            if path not in ("/v1/chat/completions", "/v1/completions",
                            "/v1/audio/transcriptions"):
                self._error(f"unknown path: {path}", 404)
                return
            if not self._check_auth():
                self._error("invalid api key", 401)
                return
            if not srv._is_ready():
                self._error("engine is not ready", 503)
                return
            if path == "/v1/audio/transcriptions":
                # 音频端点吃 multipart/form-data，不能走 _read_body 的 JSON 解析。
                self._transcribe()
                return
            try:
                body = self._read_body()
            except OverflowError as exc:
                self._error(str(exc), 413)
                return
            except ValueError as exc:
                self._error(f"invalid json body: {exc}", 400)
                return
            self._raw_request_id = f"raw-{srv.time.time_ns()}-{srv.threading.get_ident()}"
            srv._log_raw_input(self._raw_request_id, path, self._raw_request_body)
            mode = "chat" if path == "/v1/chat/completions" else "completion"
            try:
                self._generate(body, mode)
            except Exception as exc:
                srv._log("ERROR", f"unhandled request error: {exc}")
                self._reply_error(f"request failed: {exc}", 500)
        finally:
            self._http_end()

    # ------------------------------------------------------------------
    # POST /v1/audio/transcriptions（Qwen3-ASR）
    # ------------------------------------------------------------------
    def _transcribe_error(self, message, code=400):
        with srv._gen_lock:
            srv._metrics_total["transcription_errors"] += 1
        self._reply_error(message, code)

    def _read_multipart(self):
        """读取 multipart 请求体并解析；超限/格式错误抛 ValueError。"""
        try:
            n = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            raise ValueError("Content-Length 无效")
        if n <= 0:
            raise ValueError("请求体为空")
        if n > srv._asr_max_upload_bytes:
            raise ValueError(f"上传过大: {n} 字节 > 上限 {srv._asr_max_upload_bytes} 字节")
        raw = self.rfile.read(n)
        if len(raw) != n:
            raise ValueError("请求体长度与 Content-Length 不一致")
        fields, files = srv._parse_multipart_form(self.headers.get("Content-Type", ""), raw)
        return fields, files

    def _transcribe(self):
        """OpenAI 兼容的语音转写：字段 file / model / language / response_format。

        ``response_format`` 支持 ``json``（默认，返回 ``{"text": ...}``）与
        ``text``（纯文本 body）。``model`` 只做展示/忽略——单模型服务不按请求
        切换权重；``language`` 传官方语言名（如 "Chinese"/"English"）可强制语言。
        """
        req_id = f"transcribe-{srv.time.time_ns()}"
        rid = req_id[-6:]
        self._rid = rid
        if srv._asr_processor is None:
            self._transcribe_error(
                "current model does not support audio transcription "
                "(only Qwen3-ASR models expose /v1/audio/transcriptions)", 400)
            return
        try:
            fields, files = self._read_multipart()
        except ValueError as exc:
            self._transcribe_error(f"invalid multipart body: {exc}", 400)
            return

        audio_bytes = files.get("file")
        if not audio_bytes:
            self._transcribe_error("missing 'file' field (wav audio)", 400)
            return
        response_format = (fields.get("response_format") or "json").lower()
        if response_format not in ("json", "text"):
            self._transcribe_error(
                f"unsupported response_format: {response_format} (json|text)", 400)
            return
        language = fields.get("language") or None
        requested_model = fields.get("model") or ""

        from flashengine.asr_processor import audio_kwargs, decode_audio_bytes

        try:
            waveform = decode_audio_bytes(audio_bytes)
        except Exception as exc:
            self._transcribe_error(f"audio decode failed: {exc}", 400)
            return
        duration = len(waveform) / 16000.0

        # mel + prompt 构造是 CPU 侧（tokenizer 也在这里），串行化以免并发请求争用；
        # 计时统计只包住引擎推进（[DONE] 的 E2E 含 HTTP 与这一段）。
        try:
            with srv._asr_build_lock:
                built = srv._asr_processor.build(waveform, language=language)
            audio = audio_kwargs(built)
        except Exception as exc:
            self._transcribe_error(f"audio preprocessing failed: {exc}", 400)
            return
        prompt_ids = list(built["input_ids"])
        remaining = srv._max_model_len - len(prompt_ids)
        if remaining < 8:
            self._transcribe_error(
                f"prompt is {len(prompt_ids)} tokens and leaves <8 for output "
                f"(max_model_len={srv._max_model_len}); split audio into shorter chunks "
                f"(recommended <=30s)", 400)
            return
        max_tokens = min(srv._asr_max_tokens, remaining)

        sampling = srv.SamplingParams(temperature=0.0, max_tokens=max_tokens)
        try:
            with srv.engine_lock:
                seq = srv.engine.add_request(prompt_ids, sampling, audio=audio)
                st = srv._Request(seq, max_tokens, rid, t_http=self._t0)
                st.connection = self.connection
                st.endpoint = self.path
                st.stream = False
                st.client = self.client_address[0]
                st.temperature = 0.0
                st.thinking = "off"
                st.preview = (f"audio={duration:.2f}s lang={language or 'auto'} "
                              f"model={requested_model or srv._model_name}")
                st.execution_path = srv._execution_path(0.0)
                st.preempt0 = srv.engine.preemption_count
                srv._active[seq.seq_id] = st
                srv._wakeup.set()
        except Exception as exc:
            self._transcribe_error(f"audio request rejected: {exc}", 400)
            return

        try:
            text, reason, ct = srv._run_llm(st, [], None)
            srv._log_done(st, ct, reason, text)
        except (BrokenPipeError, ConnectionResetError, OSError):
            srv._cancel_http(st)
            return
        except Exception as exc:
            srv._cancel_http(st)
            srv._log("ERROR", f"{rid} transcription failed: {exc}")
            self._transcribe_error(f"transcription failed: {exc}", 500)
            return

        predicted_language, transcription = srv._format_asr_transcription(text, language)
        with srv._gen_lock:
            srv._metrics_total["transcription_requests"] += 1
            srv._metrics_total["transcription_audio_seconds"] += duration
        srv._log("INFO", f"{rid} asr audio={duration:.2f}s lang={language or 'auto'} "
                     f"detected={predicted_language or 'n/a'} "
                     f"chars={len(transcription)}")
        if response_format == "text":
            self._bytes(transcription.encode("utf-8"), "text/plain; charset=utf-8")
        else:
            self._json({"text": transcription})


    def _generate(self, body, mode):
        if not isinstance(body, dict):
            self._error("JSON body must be an object", 400)
            return
        try:
            model = body.get("model", srv._model_name)
            if model is not None and not isinstance(model, str):
                raise ValueError("'model' must be a string")
            raw_stream = body.get("stream", False)
            if not isinstance(raw_stream, bool):
                raise ValueError("'stream' must be a boolean")
            stream = raw_stream
            raw_n = body.get("n", 1)
            if isinstance(raw_n, bool) or not isinstance(raw_n, int):
                raise ValueError("'n' must be an integer")
            n = raw_n
            raw_max_tokens = body.get(
                "max_tokens", body.get("max_completion_tokens"))
            auto_continue = raw_max_tokens is None
            if auto_continue:
                requested_max_tokens = None
            else:
                if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int):
                    raise ValueError("'max_tokens' must be a positive integer")
                requested_max_tokens = raw_max_tokens
        except (TypeError, ValueError) as exc:
            self._error(f"invalid request parameters: {exc}", 400)
            return
        # 多 LoRA 路由：model 缺省 = 基座；等于某个适配器名 = 走该适配器；
        # 其它未知名字直接 400（不静默回落到基座，避免用户以为生效了）。
        if model and model != srv._model_name and model not in srv._lora_slots:
            self._error(
                f"unknown model {model!r}; available: "
                f"{[srv._model_name] + [name for name, _ in srv._lora_modules]}", 400)
            return
        lora_request = (srv.LoRARequest(lora_name=model)
                        if model and model != srv._model_name else None)
        if n != 1:
            self._error("'n' != 1 is not supported", 400)
            return
        if requested_max_tokens is not None and requested_max_tokens < 1:
            self._error("'max_tokens' must be a positive integer when supplied; "
                        "omit it for automatic EOS continuation", 400)
            return
        try:
            raw_temperature = body.get("temperature")
            temperature = (srv._default_temperature if raw_temperature is None
                           else raw_temperature)
            if isinstance(temperature, bool):
                raise ValueError("temperature 不允许布尔值")
            temperature = float(temperature)
            if not srv.math.isfinite(temperature):
                raise ValueError("temperature 不允许 NaN 或无穷大")
            temperature = max(temperature, 0.0)    # 0 = greedy
            raw_top_p = body.get("top_p")
            top_p = srv._default_top_p if raw_top_p is None else raw_top_p
            if isinstance(top_p, bool):
                raise ValueError("top_p 不允许布尔值")
            top_p = float(top_p)
            if not srv.math.isfinite(top_p):
                raise ValueError("top_p 不允许 NaN 或无穷大")
            top_p = min(max(top_p, 1e-6), 1.0)
            raw_top_k = body.get("top_k")
            if raw_top_k is None:
                top_k = srv._default_top_k
            else:
                if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int):
                    raise ValueError("top_k 必须是非负整数")
                top_k = max(raw_top_k, 0)
            # 速度口径：ignore_eos=true 时忽略 EOS、一直生成到 max_tokens，
            # 让不同模型/适配器的输出长度一致，TPS 不被「谁话多」污染。
            raw_ignore_eos = body.get("ignore_eos", False)
            if not isinstance(raw_ignore_eos, bool):
                raise ValueError("ignore_eos 必须是布尔值")
            ignore_eos = raw_ignore_eos
        except (TypeError, ValueError) as exc:
            self._error(f"invalid sampling parameters: {exc}", 400)
            return
        stop = body.get("stop")
        if stop is None:
            stop = []
        elif isinstance(stop, str):
            stop = [stop]
        elif isinstance(stop, list) and all(isinstance(s, str) for s in stop):
            stop = [s for s in stop if s]
        else:
            self._error("'stop' must be a string or an array of strings", 400)
            return
        stream_options = body.get("stream_options") or {}
        if not isinstance(stream_options, dict):
            self._error("'stream_options' must be an object", 400)
            return
        include_usage = stream_options.get("include_usage", False)
        if not isinstance(include_usage, bool):
            self._error("'stream_options.include_usage' must be a boolean", 400)
            return

        # ---- 工具调用 / 结构化输出字段（非法组合一律 400 + 中文可读信息）----
        try:
            (tools, tool_mode, choice_name, response_format,
             parallel_calls) = srv._request_tool_fields(body, mode)
            template_kwargs = srv._chat_template_kwargs(body) if mode == "chat" else {}
            constrained = srv._constraint_kind(tools, tool_mode, response_format)
            # tool_choice="none" = 客户端明确要求"不调用工具"：连工具定义都不放进 prompt，
            # 模型自然只答正文；响应也不解析工具调用（否则会把自发的调用当 tool_calls 返回）。
            template_tools = tools if tool_mode != "none" else None
            parse_tools = template_tools
            enable_thinking = srv._resolve_enable_thinking(
                body, template_kwargs, constrained is not None)
        except ValueError as exc:
            self._error(str(exc), 400)
            return

        reserve = requested_max_tokens if requested_max_tokens is not None else srv._default_reserve
        reserve = min(max(reserve, 1), srv._max_model_len - 1)
        prompt_cap = srv._max_model_len - reserve
        dropped = 0
        prompt_t0 = srv.time.perf_counter()
        try:
            if mode == "chat":
                if not body.get("messages"):
                    raise ValueError("'messages' is required")
                # 「输出无上限」的客户端（pi 会传 max_completion_tokens=24576）把预留
                # 顶到 max_model_len 附近，prompt 预算会被压到几 K 而被迫裁历史。完整
                # prompt 装得下时优先压输出预留（保底 _min_reserve token），不裁历史。
                full_ids = srv._template_ids(
                    srv.normalize_messages(body["messages"]), tools=template_tools,
                    template_kwargs=template_kwargs, enable_thinking=enable_thinking)
                _floor = min(srv._default_reserve, srv._max_model_len - 1)
                if len(full_ids) > prompt_cap and len(full_ids) <= srv._max_model_len - _floor:
                    reserve = srv._max_model_len - len(full_ids)
                    prompt_cap = srv._max_model_len - reserve
                if len(full_ids) <= prompt_cap:
                    prompt_ids, dropped = full_ids, 0
                else:
                    prompt_ids, dropped = srv._chat_prompt_ids_fit(
                        body["messages"], enable_thinking, prompt_cap,
                        tools=template_tools, template_kwargs=template_kwargs,
                        full_ids=full_ids)
                if dropped:
                    srv._log("WARN", f"context eviction: dropped {dropped} oldest message(s) "
                                 f"(prompt<={prompt_cap}tok reserve={reserve} "
                                 f"max_model_len={srv._max_model_len})")
            else:
                prompt_ids = srv._completion_prompt_ids(body)
                if len(prompt_ids) > prompt_cap:
                    dropped = len(prompt_ids) - prompt_cap
                    prompt_ids = prompt_ids[-prompt_cap:]    # 保尾部（最新内容）
                    srv._log("WARN", f"completion prompt truncated {dropped} oldest tokens "
                                 f"(prompt<={prompt_cap}tok)")
        except Exception as exc:
            try:
                _roles = [m.get("role") for m in (body.get("messages") or [])]
            except Exception:
                _roles = []
            import traceback as _tb
            _where = " | ".join(_tb.format_exc().strip().splitlines()[-3:])
            srv._log("WARN", f"prompt build failed: {exc} | msgs={len(_roles)} roles={_roles[:8]}")
            srv._log("WARN", f"  at {_where}")
            self._error(f"prompt build failed: {exc}", 400)
            return
        if not prompt_ids:
            self._error("prompt must contain at least one token", 400)
            return
        prompt_build_ms = (srv.time.perf_counter() - prompt_t0) * 1000.0

        remaining = srv._max_model_len - len(prompt_ids)
        max_tokens = (min(requested_max_tokens, remaining)
                      if requested_max_tokens is not None else remaining)
        max_tokens = max(1, max_tokens)

        constraint = None
        if constrained is not None:
            try:
                constraint = srv._build_constraint(
                    constrained, tools, choice_name, response_format)
            except ValueError as exc:
                self._error(f"约束构建失败：{exc}", 400)
                return
            except Exception as exc:     # 约束层内部错误不当成客户端错误
                srv._log("ERROR", f"约束构建内部错误：{exc}")
                self._error(f"约束构建失败：{exc}", 500)
                return

        req_id = f"chatcmpl-{srv.time.time_ns()}" if mode == "chat" else f"cmpl-{srv.time.time_ns()}"
        rid = req_id[-6:]
        self._rid = rid    # [HTTP] 行关联

        sampling = srv.SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            ignore_eos=ignore_eos)
        rejected = None
        # 约束对象随请求进引擎（引擎挂到内部 Sequence 上，采样前按状态落掩码）。登记
        # _active 必须与 add 在同一把锁内完成：否则驱动线程可能先把这条请求跑完，HTTP
        # 线程却还没登记，等待会永远落空。
        with srv.engine_lock:
            try:
                seq = srv.engine.add_request(prompt_ids, sampling, lora_request=lora_request,
                                          constraint=constraint)
            except ValueError as exc:
                seq = None
                rejected = (400, f"invalid request: {exc}")
            except Exception as exc:
                seq = None
                from flashengine.engine.requests import RequestCapacityError
                if isinstance(exc, RequestCapacityError):
                    rejected = (429, f"server overloaded: {exc}")
                else:
                    rejected = (500, f"request rejected: {exc}")
            if seq is not None:
                st = srv._Request(seq, None if auto_continue else max_tokens, rid,
                              t_http=self._t0, auto_continue=auto_continue)
                st.prompt_build_ms = prompt_build_ms
                st.connection = self.connection
                st.endpoint = self.path
                st.raw_request_id = self._raw_request_id
                st.stream = stream
                st.client = self.client_address[0]
                st.temperature = temperature
                st.top_p = top_p
                st.top_k = top_k
                st.thinking = "off" if enable_thinking is False else "on"
                st.evicted = dropped
                st.tools = len(tools or ())
                st.tool_mode = tool_mode
                st.constraint = getattr(constraint, "name", None)
                # 带 tools / response_format 的请求走"保留协议标记"的解码口径。
                st.protocol_aware = srv._needs_buffered_stream(parse_tools, response_format)
                st.preview = srv._preview(body, mode)
                st.execution_path = srv._execution_path(temperature)
                st.preempt0 = srv.engine.preemption_count
                srv._active[seq.seq_id] = st
                srv._wakeup.set()
                if st.execution_path == "eager_spec(sampling)" and st.execution_path not in srv._warned_execution_paths:
                    srv._warned_execution_paths.add(st.execution_path)
                    srv._log(
                        "WARN",
                        "Speculative Graph requires greedy sampling on this backend; "
                        "this request keeps its stochastic sampling semantics and falls back to eager spec. "
                        "Use temperature=0 for the benchmark-equivalent Graph path.",
                    )
        if rejected is not None:
            self._error(rejected[1], rejected[0])
            return

        usage = {
            "prompt_tokens": st.prompt_tokens,
            "completion_tokens": None,
            "total_tokens": None,
        }

        def emit(delta_text):
            payload = srv.json.dumps(
                srv._chunk(req_id, model, mode, delta_text), ensure_ascii=False
            ).encode("utf-8")
            self.wfile.write(b"data: " + payload + b"\n\n")
            self.wfile.flush()

        buffered = srv._needs_buffered_stream(parse_tools, response_format)
        # 增量流式只在「解码口径确定不会改写正文」时才安全：hermes 协议的调用标记是
        # 固定字面量，可以边发边拦。挂约束（路径/禁词）时输出由语法机决定，必须整段
        # 缓冲后按解析结果发，否则客户会先收到模型正文再被告知这是 tool_calls。
        incremental_tools = (buffered and bool(parse_tools) and response_format is None
                             and srv._resolved_protocol == "hermes" and enable_thinking is False
                             and not stop and constrained is None
                             and not getattr(srv.engine.config, "enable_constraints", False))
        st.incremental_protocol = incremental_tools
        try:
            if not stream:
                text, reason, ct = srv._run_llm(st, stop, None)
                parsed = srv._parse_result(text, parse_tools, response_format)
                finish = ("tool_calls"
                          if (parsed is not None and parsed.tool_calls) else reason)
                usage.update(completion_tokens=ct, total_tokens=st.prompt_tokens + ct)
                srv._log_done(st, ct, finish, text)
                message = srv._assistant_message(text, parsed) if mode == "chat" else None
                self._json(srv._openai_body(req_id, model, mode, text, finish, usage,
                                        message=message))
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self._cors()
            self.end_headers()
            self._sse_started = True

            if incremental_tools:
                from flashengine.streaming import HermesTextStream
                incremental = HermesTextStream()
                self._write_sse(srv._chunk(req_id, model, mode, role=True))

                def emit_safe(delta):
                    safe = incremental.feed(delta)
                    if safe:
                        self._write_sse(srv._chunk(req_id, model, mode, delta={"content": safe}))

                text, reason, ct = srv._run_llm(st, stop, emit_safe)
                parsed = srv._parse_result(text, parse_tools, response_format)
                finish = "tool_calls" if parsed and parsed.tool_calls else reason
                srv._log_done(st, ct, finish, text)
                content = (parsed.content or "") if parsed else ""
                if not content.startswith(incremental.sent):
                    raise RuntimeError("工具协议解析改写了已发送的正文")
                remaining = content[len(incremental.sent):]
                # An invalid or truncated tool candidate must never leak markup.
                if remaining and "<tool_call" not in remaining and "<function" not in remaining:
                    self._write_sse(srv._chunk(req_id, model, mode, delta={"content": remaining}))
                if parsed and parsed.reasoning_content:
                    self._write_sse(srv._chunk(req_id, model, mode,
                                           delta={"reasoning_content": parsed.reasoning_content}))
                if parsed and parsed.tool_calls:
                    for delta in srv._tool_call_deltas(parsed.tool_calls):
                        self._write_sse(srv._chunk(req_id, model, mode, delta=delta))
                self._write_sse(srv._chunk(req_id, model, mode, finish_reason=finish))
            elif buffered:
                # 工具/结构化请求：先整段缓冲再发。模型原生协议标记（<tool_call> /
                # <function ...> / DeepSeek 专用 token）绝不能当 content 流出去。
                text, reason, ct = srv._run_llm(st, stop, None)
                parsed = srv._parse_result(text, parse_tools, response_format)
                finish = ("tool_calls"
                          if (parsed is not None and parsed.tool_calls) else reason)
                srv._log_done(st, ct, finish, text)
                for chunk in srv._buffered_stream_chunks(req_id, model, mode, parsed,
                                                     finish):
                    self._write_sse(chunk)
            else:
                # 普通请求走原流式路径（逐 token 增量解码与推送，行为与性能口径不变）。
                if mode == "chat":
                    self._write_sse(srv._chunk(req_id, model, mode, role=True))
                text, reason, ct = srv._run_llm(st, stop, emit)
                srv._log_done(st, ct, reason, text)
                self._write_sse(srv._chunk(req_id, model, mode, finish_reason=reason))

            if include_usage:
                usage.update(completion_tokens=ct, total_tokens=st.prompt_tokens + ct)
                usage_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk" if mode == "chat" else "text_completion",
                    "created": int(srv.time.time()),
                    "model": model,
                    "choices": [],
                    "usage": usage,
                }
                self._write_sse(usage_chunk)

            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            srv._cancel_http(st)  # 客户端断开：请求已在 _run_llm 内跑完/中止
        except Exception as exc:
            srv._cancel_http(st)
            srv._log("ERROR", f"{rid} generation failed: {exc}")
            self._reply_error(f"generation failed: {exc}", 500)


