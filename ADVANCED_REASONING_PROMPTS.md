# Advanced Reasoning Prompts

**Date:** March 19, 2026  
**Total Prompts:** 21 (6 basic + 15 advanced)

---

## Overview

The reasoning benchmark now includes **15 advanced prompts** that test sophisticated reasoning capabilities beyond basic math and logic.

### Categories

| Category | Count | Evaluation |
|----------|-------|------------|
| **math** | 2 | Auto (numeric) |
| **logic** | 2 | Auto (exact_match) |
| **reasoning_chain** | 2 | Auto (numeric) |
| **advanced_perception** | 1 | Manual review |
| **advanced_sentiment** | 12 | Manual review |
| **advanced_reasoning** | 2 | Manual review |

---

## Advanced Prompts

### Advanced Perception (1)

#### adv_01_strawberry_r_count
**Task:** Count letters in a word
**Prompt:** "How many r's are in the word 'strawberry'?"
**Expected:** 3
**Tests:** Character-level perception (known LLM weakness)

---

### Advanced Sentiment Analysis (12)

These prompts test the model's ability to identify **indirectly expressed concerns** in customer feedback.

| ID | Skill Tested | Example |
|----|--------------|---------|
| adv_02 | Indirect affordability | "I'd have to think twice before spending that much" |
| adv_03 | Budget constraint | "Difficult to justify at this price range" |
| adv_04 | Multi-intent | "Subscription fee AND onboarding time" |
| adv_05 | Soft rejection | "Revisit later once budgets open up" |
| adv_06 | Hidden complaint | "Maybe your team is really busy" |
| adv_07 | UX vs bug | "Not sure if I'm doing something wrong" |
| adv_08 | Delivery ambiguity | "Hoping to have it by now" |
| adv_09 | Usability issue | "Took me a while to figure out" |
| adv_10 | Mixed sentiment | "Works great - wish cost was lighter" |
| adv_11 | Feature gap | "Couldn't find a way to integrate" |
| adv_12 | Scalability | "Not sure how practical for our size" |
| adv_13 | Indirect performance | "Time to grab coffee while waiting" |

**Expected Answers:** Qualitative categories (e.g., "Price sensitivity", "Slow performance")

---

### Advanced Reasoning (2)

#### adv_14_keyword_semantic_grouping
**Task:** Group 45 words into meaningful categories
**Word List:** expensive, costly, slow, lag, bug, glitch, confusing, support, delivery, integration, scaling, etc.
**Expected Categories:**
- pricing/cost
- performance/latency
- reliability/bugs
- usability/UX
- support/responsiveness
- delivery/logistics
- integration/compatibility
- scalability/capacity

#### adv_15_crossclimb_semantic_puzzle
**Task:** 4-letter word ladder (one letter change per step)
**Clues:**
1. Covering for your head (HAT)
2. Small animal that chases mice (CAT)
3. Flying mammal (BAT)
4. Wooden stick or rod (STICK→can't be 4 letters, so CANE/POLE/etc.)

**Expected:** Valid chain like HAT→CAT→BAT→CANE

---

## Evaluation Types

### Auto-Evaluated (6 prompts)
- **numeric**: Extract number, compare with tolerance
- **exact_match**: Case-insensitive string match

### Manual Review (15 prompts)
- **manual_review**: Requires human evaluation
- Output includes `expected_answer` for comparison
- `is_correct` is `None` (needs human review)

---

## Usage

```bash
cd /home/syd/vllm-benchmarks

# Run full reasoning benchmark (all 21 prompts)
python3 test_05_reasoning.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --iterations 3 \
    --output reasoning_results.json

# Run only advanced prompts (edit script to select)
python3 test_05_reasoning.py \
    --model Qwen/Qwen2.5-14B-Instruct \
    --concurrency 1,2 \
    --max-tokens 512
```

---

## Output Format

### Console Output

```
ACCURACY SUMMARY:
  advanced_perception: 0/1 (0.0%) [0 manual]
  advanced_reasoning: 0/2 (0.0%) [0 manual]
  advanced_sentiment: 0/12 (0.0%) [0 manual]
  logic: 1/2 (50.0%) [0 manual]
  math: 1/2 (50.0%) [0 manual]
  reasoning_chain: 1/2 (50.0%) [0 manual]
  Overall (auto-evaluated): 3/6 (50.0%)
  Manual review items: 15
```

### Detailed IO JSON

```json
{
  "prompt_id": "adv_01_strawberry_r_count",
  "category": "advanced_perception",
  "input": "How many r's...",
  "output": "There are 3 r's...",
  "expected": "3",
  "extracted": "3",
  "is_correct": null,
  "evaluation_type": "manual_review",
  "latency_ms": 245.3
}
```

---

## Manual Review Process

For the 15 manual review items:

1. **Open** `detailed_io.json`
2. **Filter** by `"evaluation_type": "manual_review"`
3. **Compare** `output` with `expected`
4. **Judge** if response captures the essence

### Review Criteria

| Category | What to Look For |
|----------|------------------|
| advanced_sentiment | Correctly identifies underlying concern |
| advanced_perception | Correct count/observation |
| advanced_reasoning | Logical grouping or valid word chain |

---

## Expected Model Performance

| Model Size | Auto-Evaluated | Manual Review Quality |
|------------|----------------|----------------------|
| 7B | 40-60% | Variable |
| 14B | 50-70% | Good |
| 32B+ | 60-80% | Very Good |

**Note:** Advanced sentiment analysis is particularly challenging due to indirect language.

---

## Common Failure Modes

### Strawberry Count (adv_01)
- **Wrong:** "2" (common LLM error)
- **Right:** "3" (s-t-r-a-w-b-e-r-r-y)

### Indirect Sentiment
- **Wrong:** Literal interpretation
- **Right:** Reading between the lines

### Word Ladder (adv_15)
- **Wrong:** Invalid words or multiple letter changes
- **Right:** Valid 4-letter words, one change at a time

---

## Integration with Master Report

The advanced prompts appear in the master report under:
- **Comparison tab**: By category accuracy
- **IO Samples tab**: With manual review flag
- **All Runs tab**: Detailed breakdown

---

## Future Enhancements

Potential additions:
- [ ] Auto-evaluation for sentiment using LLM judge
- [ ] More advanced perception tests
- [ ] Multi-hop reasoning prompts
- [ ] Code reasoning challenges
- [ ] Visual reasoning (with VLM)

---

**Status:** ✅ Implemented (15 advanced + 6 basic)  
**Version:** 3.0  
**Total Prompts:** 21
