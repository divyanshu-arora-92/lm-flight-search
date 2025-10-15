## 🧩 Problem Statement

### **Problem Statement**

The objective of this project was to build a domain-specific reasoning model capable of interpreting natural language flight-related queries and converting them into structured parameters required for a flight search system.

Specifically, the model needed to:

1. **Identify user intent** — whether the input refers to a one-way flight, a return flight, or is out of scope (OOS).
2. **Extract and normalize entities** — such as origin and destination cities, mapping them to their correct IATA codes.
3. **Resolve and normalize temporal expressions** — converting natural language date references (like “tomorrow,” “next Monday,” or “1st March”) into ISO-formatted departure and return dates.

This task goes beyond standard text classification: it requires **semantic understanding**, **temporal reasoning**, and **structured output generation**.

A key design constraint was to achieve this with **limited labeled data** while maintaining performance comparable to larger, commercial models such as Gemini Flash Lite.

---

## 🧠 Breaking Down the Problem

### **1. Intent Classification**

The first sub-task was to determine whether the query corresponds to one of the following:

* `flight_search_one_way`
* `flight_search_return`
* `out_of_scope`

This required the model to understand contextual cues — for example:

> “Find me a ticket from Delhi to Mumbai tomorrow” → one-way
> “Plan a trip from BLR to Goa next weekend and back on Tuesday” → return
> “Show me hotels near Mumbai airport” → out-of-scope

### **2. Origin & Destination Mapping**

The next challenge was to **recognize city names** and **map them to the correct IATA codes**, such as:

> “Delhi” → DEL
> “Bangalore” → BLR

This component tested the model’s **entity grounding** and **mapping consistency**, especially across varied phrasing (e.g., “Bombay” vs. “Mumbai”).

### **3. Date Identification and Resolution**

Temporal reasoning proved to be the hardest challenge.
The model needed to extract both **explicit** and **implicit** temporal references, and convert them to ISO format (`YYYY-MM-DD`), e.g.:

| Input Expression | Reference Date | Resolved ISO |
| ---------------- | -------------- | ------------ |
| “on 3rd March”   | —              | 2025-03-03   |
| “tomorrow”       | 2025-10-13     | 2025-10-14   |
| “next Friday”    | 2025-10-13     | 2025-10-17   |

Handling relative dates required **context anchoring** and **temporal reasoning** — areas where general-purpose models often struggle.

---

## 📊 Evaluation Baseline

To benchmark reasoning ability, an **evaluation dataset** was created.
I started with the **CLINC OOS evaluation dataset** as a seed, then extended it using **synthetic samples generated with GPT-4o** to cover flight-specific phrasing, date formats, and reasoning-heavy expressions.

The final evaluation set was used to compare performance between:

* **Gemini Flash Lite** (API baseline)
* **Llama 3.1 8B Instruct** (pre-fine-tuning, with CoT + 3-shot prompting)

### **Baseline Results**

| Model                                | Intent Classification | IATA Mapping | Date Resolution |
| ------------------------------------ | --------------------- | ------------ | --------------- |
| Gemini Flash Lite                    | 100%                  | 99.64%       | 93.04%          |
| Llama 3.1 8B Instruct (3-shot + CoT) | 86.27%                | 92.59%       | 40.96%          |

**Observation:**
Llama 3.1 performed reasonably well on intent and IATA mapping, but significantly underperformed in **date resolution**, indicating limitations in temporal reasoning when relying solely on prompting.

This led to the central research question:

> *Can fine-tuning improve Llama 3.1’s temporal reasoning and structured understanding, especially for date resolution, given a small but well-curated dataset?*

---

## ⚙️ Fine-Tuning Setup

To address the above question, I created a **custom fine-tuning dataset** combining synthetic and human-curated data.

* **Seed data:** CLINC OOS dataset
* **Augmented with:** GPT-4o synthetic generation
* **References used:** *The Textbooks Are All You Need* (for synthetic data design) and *Chain-of-Thought Prompting Elicits Reasoning* (for reasoning supervision)

| Dataset Split | Samples | Notes                                     |
| ------------- | ------- | ----------------------------------------- |
| Training      | 832     | Balanced distribution across intents      |
| Validation    | 135     | Used for early stopping and loss tracking |

### **Training Configuration**

| Parameter            | Value         |
| -------------------- | ------------- |
| Effective Batch Size | 16            |
| Learning Rate        | 0.0002        |
| Optimizer            | AdamW         |
| Epochs               | 2             |
| Weight Decay         | 0.05          |
| Scheduler            | Linear        |
| Adapter              | LoRA (r = 16) |
| Framework            | Unsloth       |
| Hardware             | A4 single GPU |
| Training Duration    | 40 minutes    |

---

## 📉 Fine-Tuning Loss Curve

| Epoch | Training Loss | Validation Loss |
| ----- | ------------- | --------------- |
| 1     | 0.1165        | 0.1094          |
| 2     | 0.0951        | 0.0973          |

Loss steadily decreased with no signs of overfitting — confirming a healthy training regime for this dataset size.

---

## 🚀 Post-Fine-Tuning Results

| Model                   | Intent Classification | IATA Mapping | Date Resolution |
| ----------------------- | --------------------- | ------------ | --------------- |
| Fine-tuned Llama 3.1 8B | 100%                  | 100%         | 96.99%          |

The fine-tuned model achieved **perfect classification and entity mapping**, and a **massive +56% absolute improvement** in date resolution accuracy — bringing it on par with commercial closed models like Gemini Flash Lite.

---

## 🧩 Conclusion

Fine-tuning even a moderately sized open model like **Llama 3.1 8B Instruct** can significantly enhance **domain-specific reasoning**, particularly when:

* Chain-of-Thought supervision is introduced during training,
* Dataset quality and diversity are prioritized over scale, and
* The evaluation framework isolates key reasoning dimensions (intent, entity, and temporal).

In this limited but focused setup, fine-tuning transformed Llama 3.1 from a general instruction model into a **highly specialized flight query interpreter**, matching commercial baselines with just 832 training examples.

---

## 🧩 References

* [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)
* [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)
* [CLINC OOS Dataset](https://github.com/clinc/oos-eval)
