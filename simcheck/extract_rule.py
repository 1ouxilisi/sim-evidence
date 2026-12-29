"""规则抽取器：不用模型，也能从报告里抽出陈述和字段。

存在的理由很实际——客户不会为了查一份报告去申请 API key。
一个本地工具要能开箱即用，就得有一条零依赖的路。

它比模型笨：不会把「制动刹停」理解成依赖停车间距，只会认出字面上出现的词。
但它确定性、可解释、零成本，而且每条陈述都是原文原句，证据链天然成立。

定位：默认后端。模型在后端之上做增强，不是替代。
"""

from __future__ import annotations

import re

from schema import Claim

# 结论段的入口标志。只认这一句——「测评结果」在封面标题里就有，会误中。
SEED = re.compile(r"该车型")

# 有这些词的句子才可能是「可检验陈述」，纯描述外观的不算
ACTION = re.compile(
    r"能识别|可识别|识别|制动|刹停|报警|满足|通过|保持|避让|泊车|变道|跟车|减速|"
    r"得分|分（满分|搭载|标配"
)

SPLIT = re.compile(r"(?<=[。；])")
TOO_SHORT = 14
TOO_LONG = 130
MAX_CLAIMS = 15


def _conclusion_region(text: str, span: int = 4000) -> str:
    """从「该车型」第一次出现处往后取一段，而不是全文。

    结论段之外全是封面、图表和参数表，切出来的句子不像陈述。
    按行数取窗口不靠谱——封面一行可能就是整段。
    """
    m = SEED.search(text)
    if not m:
        return text[-span:]
    start = max(0, m.start() - 100)
    return text[start: start + span]


def _clean(s: str) -> str:
    s = re.sub(r"\s+", "", s)
    s = s.strip("　 ·、，,;；:：")
    return s


def map_sentence(sentence: str, fd) -> list[str]:
    """句子里字面出现了哪些探测词，就映射到哪些字段。

    长探测词优先，短词容易误命中——这是规则法的固有代价，不掩盖。
    """
    keys, seen = [], set()
    for f in fd.fields:
        names = sorted([n for n in f.all_names() if n], key=len, reverse=True)
        for n in names:
            if len(n) >= 2 and n in sentence:
                if f.key not in seen:
                    keys.append(f.key)
                    seen.add(f.key)
                break
    return keys[:8]


def extract(doc, fd, max_claims: int = MAX_CLAIMS) -> list[Claim]:
    region = _conclusion_region(doc.raw)
    # 中文报告里换行就是断句，先把行尾换行去掉再切
    region = re.sub(r"[ \t]*\n[ \t]*", "", region)
    claims: list[Claim] = []
    seen: set[str] = set()

    for sent in re.split(r"(?<=[。])", region):
        for raw in re.split(r"(?<=[；])", sent):
            s = _clean(raw)
            if not (TOO_SHORT <= len(s) <= TOO_LONG):
                continue
            if not ACTION.search(s):
                continue
        # 去掉页码、网址这类噪声
            if re.fullmatch(r"[\d\W]+", s):
                continue
            sig = s[:24]
            if sig in seen:
                continue
            seen.add(sig)
            claims.append(
                Claim(
                    id=f"R{len(claims) + 1:02d}",
                    page=None,
                    quote=s,
                    claim=s,
                    depends=map_sentence(s, fd),
                    confidence=0.7,
                )
            )
            if len(claims) >= max_claims:
                break
        if len(claims) >= max_claims:
            break
    return claims
