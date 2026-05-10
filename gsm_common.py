import re
from typing import Dict, List, Tuple


# Template source: opencompass/opencompass/configs/datasets/gsm8k/gsm8k_gen_17d0dc.py
FEWSHOT_CONTEXT: List[Dict[str, str]] = [
    {
        "role": "user",
        "content": "Question: Angelo and Melanie want to plan how many hours over the next week they should study together for their test next week. They have 2 chapters of their textbook to study and 4 worksheets to memorize. They figure out that they should dedicate 3 hours to each chapter of their textbook and 1.5 hours for each worksheet. If they plan to study no more than 4 hours each day, how many days should they plan to study total over the next week if they take a 10-minute break every hour, include 3 10-minute snack breaks each day, and 30 minutes for lunch each day?\nLet's think step by step\nAnswer:",
    },
    {
        "role": "assistant",
        "content": "Angelo and Melanie think they should dedicate 3 hours to each of the 2 chapters, 3 hours x 2 chapters = 6 hours total.\nFor the worksheets they plan to dedicate 1.5 hours for each worksheet, 1.5 hours x 4 worksheets = 6 hours total.\nAngelo and Melanie need to start with planning 12 hours to study, at 4 hours a day, 12 / 4 = 3 days.\nHowever, they need to include time for breaks and lunch. Every hour they want to include a 10-minute break, so 12 total hours x 10 minutes = 120 extra minutes for breaks.\nThey also want to include 3 10-minute snack breaks, 3 x 10 minutes = 30 minutes.\nAnd they want to include 30 minutes for lunch each day, so 120 minutes for breaks + 30 minutes for snack breaks + 30 minutes for lunch = 180 minutes, or 180 / 60 minutes per hour = 3 extra hours.\nSo Angelo and Melanie want to plan 12 hours to study + 3 hours of breaks = 15 hours total.\nThey want to study no more than 4 hours each day, 15 hours / 4 hours each day = 3.75\nThey will need to plan to study 4 days to allow for all the time they need.\nThe answer is 4\n",
    },
    {
        "role": "user",
        "content": "Question: Mark's basketball team scores 25 2 pointers, 8 3 pointers and 10 free throws.  Their opponents score double the 2 pointers but half the 3 pointers and free throws.  What's the total number of points scored by both teams added together?\nLet's think step by step\nAnswer:",
    },
    {
        "role": "assistant",
        "content": "Mark's team scores 25 2 pointers, meaning they scored 25*2= 50 points in 2 pointers.\nHis team also scores 6 3 pointers, meaning they scored 8*3= 24 points in 3 pointers\nThey scored 10 free throws, and free throws count as one point so they scored 10*1=10 points in free throws.\nAll together his team scored 50+24+10= 84 points\nMark's opponents scored double his team's number of 2 pointers, meaning they scored 50*2=100 points in 2 pointers.\nHis opponents scored half his team's number of 3 pointers, meaning they scored 24/2= 12 points in 3 pointers.\nThey also scored half Mark's team's points in free throws, meaning they scored 10/2=5 points in free throws.\nAll together Mark's opponents scored 100+12+5=117 points\nThe total score for the game is both team's scores added together, so it is 84+117=201 points\nThe answer is 201\n",
    },
    {
        "role": "user",
        "content": "Question: Bella has two times as many marbles as frisbees. She also has 20 more frisbees than deck cards. If she buys 2/5 times more of each item, what would be the total number of the items she will have if she currently has 60 marbles?\nLet's think step by step\nAnswer:",
    },
    {
        "role": "assistant",
        "content": "When Bella buys 2/5 times more marbles, she'll have increased the number of marbles by 2/5*60 = 24\nThe total number of marbles she'll have is 60+24 = 84\nIf Bella currently has 60 marbles, and she has two times as many marbles as frisbees, she has 60/2 = 30 frisbees.\nIf Bella buys 2/5 times more frisbees, she'll have 2/5*30 = 12 more frisbees.\nThe total number of frisbees she'll have will increase to 30+12 = 42\nBella also has 20 more frisbees than deck cards, meaning she has 30-20 = 10 deck cards\nIf she buys 2/5 times more deck cards, she'll have 2/5*10 = 4 more deck cards.\nThe total number of deck cards she'll have is 10+4 = 14\nTogether, Bella will have a total of 14+42+84 = 140 items\nThe answer is 140\n",
    },
    {
        "role": "user",
        "content": "Question: A group of 4 fruit baskets contains 9 apples, 15 oranges, and 14 bananas in the first three baskets and 2 less of each fruit in the fourth basket. How many fruits are there?\nLet's think step by step\nAnswer:",
    },
    {
        "role": "assistant",
        "content": "For the first three baskets, the number of apples and oranges in one basket is 9+15=24\nIn total, together with bananas, the number of fruits in one basket is 24+14=38 for the first three baskets.\nSince there are three baskets each having 38 fruits, there are 3*38=114 fruits in the first three baskets.\nThe number of apples in the fourth basket is 9-2=7\nThere are also 15-2=13 oranges in the fourth basket\nThe combined number of oranges and apples in the fourth basket is 13+7=20\nThe fourth basket also contains 14-2=12 bananas.\nIn total, the fourth basket has 20+12=32 fruits.\nThe four baskets together have 32+114=146 fruits.\nThe answer is 146\n",
    },
]


QUESTION_PROMPT_TEMPLATE_COT = "Question: {question}\nLet's think step by step\nAnswer:"
QUESTION_PROMPT_TEMPLATE_DIRECT = "Question: {question}\nAnswer:"

PROMPT_VARIANTS = ("default", "fewshot", "zeroshot", "direct", "fewshot_direct")


def _normalize_prompt_variant(prompt_variant: str) -> str:
    variant = (prompt_variant or "default").strip().lower()
    if variant == "default":
        return "fewshot"
    if variant not in PROMPT_VARIANTS:
        raise ValueError(
            f"Unknown prompt variant: {prompt_variant}. "
            f"Use one of: {', '.join(PROMPT_VARIANTS)}"
        )
    return variant


def build_prompt(question: str, tokenizer, prompt_variant: str = "default") -> Tuple[str, str]:
    variant = _normalize_prompt_variant(prompt_variant)
    if variant in {"fewshot", "zeroshot"}:
        prompt_text = QUESTION_PROMPT_TEMPLATE_COT.format(question=question)
    else:
        prompt_text = QUESTION_PROMPT_TEMPLATE_DIRECT.format(question=question)

    if not hasattr(tokenizer, "apply_chat_template"):
        raise RuntimeError("Tokenizer does not support apply_chat_template.")

    context = []
    if variant in {"fewshot", "fewshot_direct"}:
        context.extend(FEWSHOT_CONTEXT)
    context.append({"role": "user", "content": prompt_text})

    try:
        prompt = tokenizer.apply_chat_template(
            context,
            add_generation_prompt=True,
            tokenize=False,
        )
    except ImportError as exc:
        if "jinja2" not in str(exc).lower():
            raise
        blocks = []
        for msg in context:
            role = str(msg.get("role", "user")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if role == "assistant":
                blocks.append(f"Assistant: {content}")
            else:
                blocks.append(f"User: {content}")
        blocks.append("Assistant:")
        prompt = "\n\n".join(blocks)
    return prompt_text, prompt


def gsm8k_dataset_postprocess(text: str) -> str:
    if text is None:
        return "NULL"
    text = str(text)
    if "#### " in text:
        return text.split("#### ", 1)[1].replace(",", "").strip()
    numbers = re.findall(r"\-?\d+\.\d+|\-?\d+", text.replace(",", ""))
    if not numbers:
        return "NULL"
    return numbers[-1]


def gsm8k_postprocess(text: str) -> str:
    if text is None:
        return "NULL"
    text = str(text)
    text = text.split("Question:")[0]
    numbers = re.findall(r"\-?\d+\.\d+|\-?\d+", text.replace(",", ""))
    if not numbers:
        return "NULL"
    return numbers[-1]


class Gsm8kEvaluator:
    def is_equal(self, pred, refer):
        if pred == refer:
            return True
        try:
            pred_value = float(str(pred).replace(",", "").strip())
            refer_value = float(str(refer).replace(",", "").strip())
            return abs(pred_value - refer_value) < 1e-6
        except Exception:
            return False
