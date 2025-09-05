from lfm2_translate.util import is_japanese


def test_is_japanese_true():
    assert is_japanese("こんにちは") is True
    assert is_japanese("英語と日本語 mixed") is True


def test_is_japanese_false():
    assert is_japanese("hello world") is False
    assert is_japanese("12345 !? ") is False

