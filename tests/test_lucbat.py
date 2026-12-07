"""Unit tests for the free-track Vietnamese Lục Bát prosody scorer."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from free_lucbat.lucbat_rules import (
    check_bat_tones,
    check_luc_tones,
    evaluate_lucbat_continuation,
    extract_rhyme_core,
    rhymes_match,
    strip_tone,
    tokenize_line,
)


def test_rhyme_core_cases():
    assert extract_rhyme_core("hương") == "ương"
    assert extract_rhyme_core("sương") == "ương"
    assert extract_rhyme_core("hoa") == extract_rhyme_core("qua") == extract_rhyme_core("xa") == "a"
    assert extract_rhyme_core("mùa") == extract_rhyme_core("chùa") == "ua"
    assert extract_rhyme_core("mùa") != extract_rhyme_core("hoa")
    assert extract_rhyme_core("xuân") == extract_rhyme_core("quân") == extract_rhyme_core("thân") == "ân"
    assert extract_rhyme_core("quê") == extract_rhyme_core("về") == "ê"
    assert extract_rhyme_core("tuy") == extract_rhyme_core("đi") == extract_rhyme_core("kỳ") == "i"
    assert extract_rhyme_core("vui") == extract_rhyme_core("núi") == "ui"
    assert extract_rhyme_core("vui") != extract_rhyme_core("đi")
    assert extract_rhyme_core("giêng") == extract_rhyme_core("riêng") == "iêng"
    assert extract_rhyme_core("gì") == extract_rhyme_core("đi") == "i"
    assert extract_rhyme_core("tay") != extract_rhyme_core("tai")


def test_tones():
    assert strip_tone("hương") == ("hương", "ngang")
    assert strip_tone("đồng") == ("đông", "huyen")
    assert strip_tone("nắng") == ("năng", "trac")
    assert check_luc_tones(tokenize_line("trăm năm trong cõi người ta"))
    assert check_bat_tones(tokenize_line("chữ tài chữ mệnh khéo là ghét nhau"))


def test_valid_continuation_passes():
    prompt = ["vầng trăng tỏa sáng bên thềm", "gió thu khe khẽ ru êm giấc nồng"]
    reply = "đường quê lặng lẽ mênh mông\nbóng dừa soi xuống dòng sông êm đềm"
    res = evaluate_lucbat_continuation(prompt, reply)
    assert res["score"] == 1.0
    assert all(res[k] for k in ("format_6_8", "rhyme_link", "rhyme_inner", "tone_law"))


def test_slant_rhyme_rejected_under_strict_van_chinh():
    # Truyện Kiều opening uses vần thông (nhau/dâu/đau); strict scorer catches this as partial (0.5)
    prompt = ["trăm năm trong cõi người ta", "chữ tài chữ mệnh khéo là ghét nhau"]
    reply = "trải qua một cuộc bể dâu\nnhững điều trông thấy mà đau đớn lòng"
    res = evaluate_lucbat_continuation(prompt, reply)
    assert res["format_6_8"] and res["tone_law"]
    assert not res["rhyme_link"] and not res["rhyme_inner"]
    assert res["score"] == 0.5


def test_wrong_syllables_fails():
    prompt = ["vầng trăng tỏa sáng bên thềm", "gió thu khe khẽ ru êm giấc nồng"]
    reply = "đường quê lặng mênh mông\nbóng dừa soi xuống dòng sông êm đềm"
    res = evaluate_lucbat_continuation(prompt, reply)
    assert res["score"] < 1.0
    assert not res["format_6_8"]


def test_exact_word_repeat_not_valid_rhyme():
    assert not rhymes_match("nồng", "nồng")
    prompt = ["vầng trăng tỏa sáng bên thềm", "gió thu khe khẽ ru êm giấc nồng"]
    reply = "đường quê lặng lẽ mênh nồng\nbóng dừa soi xuống dòng sông êm đềm"
    res = evaluate_lucbat_continuation(prompt, reply)
    assert not res["rhyme_link"]
    assert res["score"] < 1.0


def test_copying_prompt_scores_zero():
    prompt = ["vầng trăng tỏa sáng bên thềm", "gió thu khe khẽ ru êm giấc nồng"]
    res = evaluate_lucbat_continuation(prompt, "\n".join(prompt))
    assert res["score"] == 0.0


def test_extra_explanation_fails():
    prompt = ["vầng trăng tỏa sáng bên thềm", "gió thu khe khẽ ru êm giấc nồng"]
    reply = "Đây là 2 câu tiếp theo:\nđường quê lặng lẽ mênh mông\nbóng dừa soi xuống dòng sông êm đềm"
    res = evaluate_lucbat_continuation(prompt, reply)
    assert res["score"] == 0.0
