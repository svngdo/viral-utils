from deep_translator import MyMemoryTranslator


def translate(text: str, source: str = "zh-CN", target: str = "vi-VN") -> str:
    translated = MyMemoryTranslator(source=source, target=target).translate(
        text, return_all=False
    )

    if not isinstance(translated, str):
        raise TypeError("Expected a single translated string")

    return translated
