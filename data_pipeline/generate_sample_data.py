"""Generate realistic synthetic logistics hotline datasets (Intent + Slot NER) for Phase 1.

Intentionally injects real-world data imperfections so Phase 1 scripts can demonstrate:
- PII desensitization (phones, 15-digit 77-waybills, SF/YT waybills, person names)
- Zero-width characters & abnormal whitespace
- Exact duplicates & conflicting labels (majority-resolvable + ambiguous ties)
- Long-tail classes (< 30 samples)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

INTENT_TEMPLATES: dict[str, tuple[int, list[str]]] = {
    "查询物流轨迹": (
        160,
        [
            "帮我查一下单号{waybill}现在到哪里了",
            "我的快递{waybill}物流怎么两天没更新了",
            "你好，查一下手机号{phone}名下的快递进度",
            "请问{waybill}这个件什么时候能送到",
            "帮我看看快递到哪个网点了，单号是{waybill}",
        ],
    ),
    "催促派送": (
        130,
        [
            "快递{waybill}已经到网点了怎么还不派送，帮我催一下",
            "我这件很急，单号{waybill}能不能今天下午送到",
            "派送员一直没联系我，麻烦帮我催促一下，电话{phone}",
            "都显示正在派件三个小时了，麻烦快点送过来",
            "能帮我加急派送吗，单号{waybill}里面是急用物品",
        ],
    ),
    "快件遗失投诉": (
        110,
        [
            "我的快递{waybill}显示签收了但我根本没收到，我要投诉",
            "快递丢了怎么办，单号{waybill}你们怎么理赔",
            "包裹送过来外包装都破损了里面的东西也少了",
            "快递员没经同意直接放驿站结果件丢了，我要投诉理赔",
            "单号{waybill}快一周没物流了是不是弄丢了",
        ],
    ),
    "修改收件地址": (
        95,
        [
            "单号{waybill}我想修改一下收件地址可以吗",
            "地址填错了，麻烦帮我改成新的收货地址",
            "我临时出差了，快递{waybill}能转寄到另一个城市吗",
            "帮我把收件人电话改成{phone}，顺便改一下地址",
        ],
    ),
    "转人工": (
        100,
        [
            "听不懂你在说什么，帮我转人工客服",
            "我要找真人客服处理这个问题",
            "转人工谢谢，机器人解决不了",
            "快点给我接人工坐席，我有急事",
        ],
    ),
    "寄件咨询": (
        85,
        [
            "我想寄个快递到上海大概多少钱，怎么预约上门取件",
            "你们生鲜水果能寄吗，运费怎么算",
            "请问寄到北京几天能到，上门取件最晚几点",
            "我手机号{phone}想预约快递员下午来取件",
        ],
    ),
    "拒收退回": (
        70,
        [
            "单号{waybill}这个件我不要了，帮我直接拒收退回",
            "麻烦拦截一下{waybill}退回给发件人",
            "买错了东西，快递还没送到能直接申请退回吗",
        ],
    ),
    "运费争议": (
        65,
        [
            "这个件才一公斤怎么收了我三十块运费，是不是算错了",
            "运费太贵了，单号{waybill}的计费明细帮我核实一下",
            "之前说好首重十二块怎么扣了我二十多",
        ],
    ),
    "开具发票": (
        22,  # Long-tail class (< 30)
        [
            "我寄件的运费怎么开电子发票，单号{waybill}",
            "麻烦帮我补开发票，手机号{phone}刚付完运费",
            "电子发票抬头填错了能重开吗",
        ],
    ),
    "保价理赔咨询": (
        18,  # Long-tail class (< 30)
        [
            "贵重物品寄件怎么买保价，保价费率是多少",
            "我买了保价的快递{waybill}损坏了怎么申请全额赔付",
            "手机寄丢了有保价需要提供什么价值证明",
        ],
    ),
    "网点营业时间查询": (
        15,  # Long-tail class (< 30)
        [
            "请问朝阳区网点晚上几点下班，我自己过去自提",
            "周末你们网点正常营业吗，单号{waybill}想去自取",
        ],
    ),
}

RAW_SURNAMES = ["陈", "赵", "钱", "孙", "周", "吴", "郑", "王", "冯", "褚"]
RAW_GIVEN = ["明轩", "思琪", "建国", "秀英", "子涵", "浩然", "雨婷", "志强", "欣怡", "伟"]
CITY_NOISE = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京", "苏州", "天津"]


def _rand_phone(rng: random.Random) -> str:
    return "1" + rng.choice("35789") + "".join(rng.choices("0123456789", k=9))


def _rand_waybill(rng: random.Random) -> str:
    if rng.random() < 0.65:
        return "77" + "".join(rng.choices("0123456789", k=13))
    prefix = rng.choice(["SF", "YT", "YD", "ZT", "JT"])
    return prefix + "".join(rng.choices("0123456789", k=12))


def _rand_name(rng: random.Random) -> str:
    return rng.choice(RAW_SURNAMES) + rng.choice(RAW_GIVEN)


def generate_intent_dataset(seed: int = 42) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    for label, (count, templates) in INTENT_TEMPLATES.items():
        for idx in range(count):
            tpl = rng.choice(templates)
            text = tpl.format(waybill=_rand_waybill(rng), phone=_rand_phone(rng))
            # Add natural phrasing variation so samples are distinct
            if idx % 4 == 1:
                text = f"你好，{text}"
            elif idx % 4 == 2:
                text = f"{text}，在{rng.choice(CITY_NOISE)}这边"
            elif idx % 4 == 3:
                text = f"请问一下，{text}，谢谢"
            # Inject occasional zero-width char / extra spaces
            if rng.random() < 0.08:
                text = text[:3] + "\u200b  " + text[3:]
            rows.append({"text": text, "label": label})

    # Inject exact duplicates (~5%)
    dup_samples = rng.sample(rows, k=45)
    rows.extend(dict(r) for r in dup_samples)

    # Inject majority-resolvable label conflicts (2 vs 1)
    conflict_cases = [
        ("快递三天没动静了到底怎么回事", ["催促派送", "催促派送", "查询物流轨迹"]),
        ("显示签收了但我没拿到件", ["快件遗失投诉", "快件遗失投诉", "查询物流轨迹"]),
        ("太慢了帮我找人处理一下", ["转人工", "转人工", "催促派送"]),
    ]
    for txt, lbls in conflict_cases:
        for lbl in lbls:
            rows.append({"text": txt, "label": lbl})

    # Inject tie conflicts (1 vs 1 -> should be dropped by eda_and_clean)
    rows.append({"text": "帮我看看这个件能不能改一下", "label": "修改收件地址"})
    rows.append({"text": "帮我看看这个件能不能改一下", "label": "查询物流轨迹"})

    rng.shuffle(rows)
    return rows


def generate_slot_dataset(num_samples: int = 300, seed: int = 42) -> list[dict[str, object]]:
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []

    for i in range(num_samples):
        waybill = _rand_waybill(rng)
        phone = _rand_phone(rng)
        receiver = _rand_name(rng)
        sender = _rand_name(rng)

        pattern = i % 4
        if pattern == 0:
            text = f"查一下单号{waybill}，收件人{receiver}，手机号{phone}"
            pairs = [("单号", waybill), ("收件人", receiver), ("手机号码", phone)]
        elif pattern == 1:
            text = f"发件人{sender}寄出的{waybill}麻烦帮催一下派送"
            pairs = [("发件人", sender), ("单号", waybill)]
        elif pattern == 2:
            text = f"你好我电话是{phone}，想修改收件人{receiver}的快递{waybill}"
            pairs = [("手机号码", phone), ("收件人", receiver), ("单号", waybill)]
        else:
            text = f"发件人{sender}给收件人{receiver}寄的单号{waybill}联系电话{phone}"
            pairs = [("发件人", sender), ("收件人", receiver), ("单号", waybill), ("手机号码", phone)]

        entities = []
        search_from = 0
        for ent_type, val in pairs:
            start = text.index(val, search_from)
            end = start + len(val)
            entities.append({"type": ent_type, "value": val, "start": start, "end": end})
            search_from = end

        rows.append({"text": text, "entities": entities})

    return rows


def _save_jsonl(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic logistics hotline datasets.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    intent_rows = generate_intent_dataset(seed=args.seed)
    slot_rows = generate_slot_dataset(num_samples=300, seed=args.seed)

    _save_jsonl(intent_rows, args.output_dir / "intent.jsonl")
    _save_jsonl(slot_rows, args.output_dir / "slot.jsonl")
    print(f"Generated {len(intent_rows)} intent rows & {len(slot_rows)} slot rows -> {args.output_dir}")


if __name__ == "__main__":
    main()
