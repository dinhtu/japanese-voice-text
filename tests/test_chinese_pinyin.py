import time

import pytest

from app.services.chinese_pinyin import hanzi_for_pinyin


@pytest.mark.parametrize("pinyin, hanzi", [
    # The reported search: a name outside the textbooks, with tone marks and capitals.
    ("Wǒ xiǎng qù Yuènán", "我想去越南"),
    ("wo xiang qu yuenan", "我想去越南"),
    ("wo3 xiang3 qu4 yue4 nan2", "我想去越南"),
    ("wo shi yuenanren", "我是越南人"),
    ("wo zai henei gongzuo", "我在河内工作"),
    ("huzhiming", "胡志明"),
    ("shunhua", "顺化"),
    ("xialongwan", "下龙湾"),
    ("xi'an", "西安"),
    ("chongqing", "重庆"),
    ("riben", "日本"),
    ("meiguo", "美国"),
])
def test_names_outside_hsk(pinyin, hanzi):
    assert hanzi_for_pinyin(pinyin) == hanzi


@pytest.mark.parametrize("pinyin, hanzi", [
    ("Wǒ", "我"), ("wo3", "我"), ("wo", "我"), ("WO", "我"),
    ("mā", "妈"), ("ma3", "马"), ("ma", "吗"), ("shi", "是"), ("hao", "好"), ("shui", "水"),
    ("kuai", "快"), ("xian", "先"), ("beijing", "北京"), ("xuesheng", "学生"),
    ("xue2sheng5", "学生"), ("xue2sheng1", "学生"), ("lvse", "绿色"), ("lü4 shī1", "律师"),
    ("nuer", "女儿"), ("nüer", "女儿"), ("nu:3'er2", "女儿"), ("yidianr", "一点儿"), ("nar", "哪儿"),
    ("yinhang", "银行"), ("zhangda", "长大"), ("xingli", "行李"),
])
def test_words(pinyin, hanzi):
    assert hanzi_for_pinyin(pinyin) == hanzi


@pytest.mark.parametrize("pinyin, hanzi", [
    ("yi2ge4", "一个"), ("yige", "一个"), ("bu2 shi4", "不是"), ("wo you yi ge meimei", "我有一个妹妹"),
])
def test_tone_changes_of_yi_and_bu(pinyin, hanzi):
    assert hanzi_for_pinyin(pinyin) == hanzi


@pytest.mark.parametrize("pinyin, hanzi", [
    ("wo ai ni", "我爱你"), ("woaini", "我爱你"), ("nǐ hǎo ma", "你好吗"), ("ni3 hao3 ma5", "你好吗"),
    ("wo shi xuesheng", "我是学生"), ("ta shi wo de pengyou", "他是我的朋友"),
    ("peng you", "朋友"), ("dian shi", "电视"), ("ren shi", "认识"), ("lao shi", "老师"),
    ("sanbu", "散步"), ("zou ba", "走吧"), ("hen gaoxing renshi ni", "很高兴认识你"),
    ("qing wen cesuo zai nar", "请问厕所在哪儿"),
    ("jintian tianqi hen hao women yiqi qu gongyuan sanbu ba", "今天天气很好我们一起去公园散步吧"),
    ("jīntiān tiānqì hěn hǎo wǒmen yìqǐ qù gōngyuán sànbù ba", "今天天气很好我们一起去公园散步吧"),
    ("wo de pengyou mingtian yao qu beijing kan ta de baba mama", "我的朋友明天要去北京看他的爸爸妈妈"),
    ("zhong1 hua2 ren2 min2 gong4 he2 guo2", "中华人民共和国"),
    ("wo xiang qu zhong guo xue xi han yu", "我想去中国学习汉语"),
])
def test_phrases_and_sentences(pinyin, hanzi):
    assert hanzi_for_pinyin(pinyin) == hanzi


@pytest.mark.parametrize(
    "pinyin", ["fiao4", "qwerty", "hsk3", "n1", "hello, world", "你好", "", "  "]
)
def test_not_pinyin_of_known_words(pinyin):
    assert hanzi_for_pinyin(pinyin) is None


def test_longest_text_is_quick():
    hanzi_for_pinyin("wo")  # loads the lexicon
    started = time.perf_counter()
    assert hanzi_for_pinyin("wo shi xuesheng " * 15) == "我是学生" * 15
    assert len(hanzi_for_pinyin("zhuang" * 42)) == 42
    assert time.perf_counter() - started < 1.0
