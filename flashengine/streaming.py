"""Conservative incremental text release for Hermes tool responses."""


class HermesTextStream:
    """Release ordinary text while withholding potential protocol markers.

    Once a marker starts, leave the rest for the existing complete parser.  This
    deliberately handles only the unambiguous prefix; tools are never executed
    from a partial token stream.
    """

    MARKERS = ("<tool_call>", "<function", "<think", "</think", "<|im_", "<｜｜tool")

    def __init__(self):
        self.pending = ""
        self.sent = ""
        self.blocked = False

    def feed(self, delta):
        if self.blocked:
            return ""
        self.pending += delta
        cut = len(self.pending)
        for marker in self.MARKERS:
            index = self.pending.find(marker)
            if index >= 0:
                cut = min(cut, index)
                self.blocked = True
            else:
                for size in range(1, min(len(marker) - 1, len(self.pending)) + 1):
                    if self.pending.endswith(marker[:size]):
                        cut = min(cut, len(self.pending) - size)
        safe = self.pending[:cut]
        if not self.sent:
            safe = safe.lstrip()
        # Complete parser strips outer whitespace; keep a potentially final tail.
        safe = safe.rstrip()
        if not safe:
            if self.blocked:
                self.pending = ""
            return ""
        # Retain the whitespace until it is known to be internal content.
        consumed = len(self.pending[:cut].rstrip())
        self.pending = "" if self.blocked else self.pending[consumed:]
        self.sent += safe
        return safe

class IncrementalText:
    def __init__(self, tokenizer, *, strip=(), skip_special=True):
        self.tokenizer = tokenizer
        self.strip = tuple(x for x in strip if x)
        self.pending = ""
        from tokenizers.decoders import DecodeStream
        self.decoder = DecodeStream(skip_special_tokens=skip_special)
        self.skip_special = skip_special

    @staticmethod
    def suffix_hold(text, markers):
        return max((n for marker in markers for n in range(1, min(len(marker)-1, len(text))+1)
                    if text.endswith(marker[:n])), default=0)

    def feed(self, ids):
        chunks = []
        for token in ids:
            piece = self.decoder.step(self.tokenizer.backend_tokenizer, int(token))
            if piece:
                chunks.append(piece)
        self.pending += "".join(chunks)
        for marker in self.strip:
            self.pending = self.pending.replace(marker, "")
        hold = self.suffix_hold(self.pending, self.strip)
        delta = self.pending[:-hold] if hold else self.pending
        self.pending = self.pending[-hold:] if hold else ""
        return delta


class StopStream:
    def __init__(self, stops=()):
        self.stops = tuple(s for s in (stops or ()) if s)
        self.pending = ""
        self.stopped = False

    def feed(self, text, final=False):
        if self.stopped:
            return "", True
        self.pending += text
        hits = [i for s in self.stops if (i := self.pending.find(s)) >= 0]
        if hits:
            self.stopped = True
            result = self.pending[:min(hits)]
            self.pending = ""
            return result, True
        hold = 0 if final else IncrementalText.suffix_hold(self.pending, self.stops)
        result = self.pending[:-hold] if hold else self.pending
        self.pending = self.pending[-hold:] if hold else ""
        return result, False
