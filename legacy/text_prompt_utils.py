import re
from dataclasses import dataclass
from typing import Dict, List, Tuple



# 器官 ID 和标准名称
ORGAN_LIST: List[Tuple[int, str]] = [
    (1, "Bladder"),
    (2, "Bone"),
    (3, "Obturator Internus"),
    (4, "Peripheral Zone"),
    (5, "Transition Zone"),
    (6, "Rectum"),
    (7, "Seminal Vesicle"),
    (8, "Neurovascular Bundle"),
]

ORGAN_ID_TO_NAME: Dict[int, str] = dict(ORGAN_LIST)


# Synonym dictionary
ORGAN_SYNONYMS: Dict[int, List[str]] = {
    1: [
        "bladder",
        "urinary bladder",
        "segment bladder",
        "show bladder",
        "find bladder",
        "膀胱",
    ],
    2: [
        "bone",
        "bones",
        "pelvic bone",
        "pelvic bones",
        "bony structure",
        "骨",
        "骨骼",
    ],
    3: [
        "obturator internus",
        "obturator internus muscle",
        "obturator",
        "oi",
        "闭孔内肌",
    ],
    4: [
        "peripheral zone",
        "pz",
        "prostate peripheral zone",
        "外周带",
        "前列腺外周带",
    ],
    5: [
        "transition zone",
        "transitional zone",
        "tz",
        "prostate transition zone",
        "移行带",
        "前列腺移行带",
    ],
    6: [
        "rectum",
        "rectal region",
        "rectal wall",
        "直肠",
    ],
    7: [
        "seminal vesicle",
        "seminal vesicles",
        "sv",
        "精囊",
        "精囊腺",
    ],
    8: [
        "neurovascular bundle",
        "neurovascular bundles",
        "nvb",
        "nerve vascular bundle",
        "神经血管束",
    ],
}


@dataclass
class ParsedPrompt:
    """
    保存 text prompt 解析后的结果。

    organ_id:
        模型真正需要的 prompt ID。

    organ_name:
        标准器官名称。

    matched_text:
        在用户输入中匹配到的关键词 / synonym。

    normalized_prompt:
        归一化后的用户输入，方便 debug。
    """
    organ_id: int
    organ_name: str
    matched_text: str
    normalized_prompt: str


def normalize_text(text: str) -> str:
    """
    归一化用户输入。

    教学点：
    用户可能输入：
        "Please segment the Bladder!"
        "show-bladder"
        "  BLADDER  "

    这些都应该被统一处理成更容易匹配的形式。
    """
    text = text.lower().strip()

    # 把常见标点替换为空格
    text = re.sub(r"[_\-/,:;.!?()\[\]{}]", " ", text)

    # 多个空格合并成一个空格
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def safe_name(name: str) -> str:
    """
    把器官名转换成适合文件名的形式。

    例子：
        "Peripheral Zone" -> "peripheral_zone"
    """
    return name.lower().replace(" ", "_").replace("/", "_")


def parse_prompt_text(prompt_text: str) -> ParsedPrompt:
    """
    把自然语言 prompt 解析成 organ_id。

    Args:
        prompt_text:
            用户输入，例如：
                "please segment the bladder"
                "show me the rectum"
                "find neurovascular bundle"

    Returns:
        ParsedPrompt

    Raises:
        ValueError:
            没有找到器官，或者匹配到多个器官导致歧义。

    教学点：
    当前是 rule-based text parser。
    这不是 BERT 或 LLM，但对本项目的 8 个固定器官已经足够稳定。
    """
    normalized = normalize_text(prompt_text)

    matches = []

    for organ_id, synonyms in ORGAN_SYNONYMS.items():
        for synonym in synonyms:
            syn_norm = normalize_text(synonym)

            # 中文没有空格边界，用 substring 匹配即可。
            # 英文也用 substring，但我们不加入过短且容易误匹配的词，例如 "zone"。
            if syn_norm and syn_norm in normalized:
                matches.append((organ_id, ORGAN_ID_TO_NAME[organ_id], syn_norm))
                break

    if len(matches) == 0:
        supported = ", ".join(name for _, name in ORGAN_LIST)
        raise ValueError(
            f"无法从 prompt 中识别器官: '{prompt_text}'.\n"
            f"支持的器官包括: {supported}\n"
            f"你可以输入类似: 'segment bladder', 'show rectum', 'find PZ'."
        )

    # 如果多个 synonym 同时命中，优先选匹配文本最长的那个。
    # 例如 "neurovascular bundle" 比 "bundle" 更具体。
    matches = sorted(matches, key=lambda x: len(x[2]), reverse=True)

    best_match = matches[0]
    best_length = len(best_match[2])

    tied_matches = [m for m in matches if len(m[2]) == best_length]
    unique_organ_ids = set(m[0] for m in tied_matches)

    if len(unique_organ_ids) > 1:
        raise ValueError(
            f"prompt 存在歧义，匹配到多个器官: {tied_matches}\n"
            f"请更具体地输入，例如 'peripheral zone' 或 'transition zone'."
        )

    organ_id, organ_name, matched_text = best_match

    return ParsedPrompt(
        organ_id=organ_id,
        organ_name=organ_name,
        matched_text=matched_text,
        normalized_prompt=normalized
    )


def print_supported_prompts() -> None:
    """
    打印当前支持的器官和 synonyms。
    """
    print("========== Supported Text Prompts ==========")
    for organ_id, organ_name in ORGAN_LIST:
        print(f"{organ_id}: {organ_name}")
        print(f"   synonyms: {', '.join(ORGAN_SYNONYMS[organ_id])}")
    print("============================================")


if __name__ == "__main__":
    # 简单测试
    print_supported_prompts()

    test_prompts = [
        "please segment the bladder",
        "show me the rectum",
        "find PZ",
        "segment transition zone",
        "where is the neurovascular bundle",
        "膀胱",
    ]

    print("\n========== Parser Test ==========")
    for prompt in test_prompts:
        result = parse_prompt_text(prompt)
        print(
            f"Input: {prompt:<40s} -> "
            f"ID={result.organ_id}, Organ={result.organ_name}, Matched='{result.matched_text}'"
        )