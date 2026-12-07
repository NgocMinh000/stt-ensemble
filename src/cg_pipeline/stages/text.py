import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text.casefold())
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def transcript(segments: list[dict], *, hypothesis: bool = False) -> str:
    ordered = sorted(segments, key=lambda segment: (segment["start"], segment["end"]))
    text = " ".join(segment["text"] for segment in ordered)
    if hypothesis:
        text = text.replace("[CẦN KIỂM TRA AUDIO]", "")
    return normalize(text)
