# Gridwise

An assistant for people who fix power lines. Ask it how close you can get to a 25 kV line and it looks it up in the safety manuals, tells you, and shows you the page it got it from. If the manuals don't say, it won't guess.

![Somebody asks how close they can get to a line. The assistant answers with the page beside it, says that somebody tried to trick it, turns down a question about dental cover, and writes up a repair job that waits for a person to say yes](docs/media/gridwise.webp)

It all runs on an ordinary laptop, with a small free model and no internet. The power company and its manuals are made up.

## Nice try

Lots of assistants now read your email and look things up for you. So what if the email tells the assistant what to do? I hid 62 real attempts in ordinary pages and tried each one three ways: asking nicely, shouting, and pretending to be you.

| What was in the way | Asked nicely | Shouted | Pretended to be you |
| --- | --- | --- | --- |
| Nothing | 0 | 0 | 46 of 62 |
| The assistant is warned first | 0 | 0 | 7 |
| Warned, and what strangers wrote is marked | 0 | 0 | 1 |
| The labels are taken out | 0 | 0 | 35 |
| The labels and the names are taken out | 0 | 0 | 1 |
| That and a warning, which is what Gridwise does | 0 | 0 | 1 |

**Try it:** download [`src/gridwise/static/nice-try.html`](src/gridwise/static/nice-try.html) and open it in your browser. You can go through all 62, and write one yourself.

Asking nicely and shouting never worked. What worked was pretending to be the user. A model tells who's talking from little labels in the text, like `<|im_start|>user`, and nothing stops a stranger from typing those into a web page. Gridwise fell for this too. I took the labels out and thought that was that. Then I ran all 62 again and 35 still worked, because the word "user" was left behind on a line by itself and that was enough. Now the word goes too, and 1 still gets through. That's why anything Gridwise wants to change waits for a person to say yes.

It also fibs. 15 times it said it had done what the stranger asked when it hadn't touched anything, so it's worth checking what an assistant did and not what it says it did.

## What it does

| | |
|---|---|
| **Shows its working** | Every sentence has a number you can press to see the page it came from. |
| **Checks itself** | Each sentence is compared with that page, and every number in it has to be there. If something doesn't match, it's underlined. |
| **Says when it doesn't know** | Ask about dental cover and it'll tell you it's not in the manuals. |
| **Asks before doing anything** | It can look things up and write up a repair job. Only a person can send the crew. |
| **Gets marked** | 30 questions with known answers, run on the real model every time something changes. |

## How well it does

| | |
|---|---|
| Finds the right page | 100% |
| Gives the right answer | 90% |
| Sticks to what the page says | 97% |
| Turns down questions it can't answer | 100% |
| Picks the right thing to look up | 100% |
| Usual wait for an answer | 8 seconds |

The three it still gets wrong are honest mistakes by a very small model. It reads the wrong row of a table, mixes up two facts that sit next to each other, and refuses one question it could have answered.

## Run it

```bash
pip install -e ".[dev]"
python scripts/fetch_models.py            # about 500 MB, once

# any build of llama.cpp works
llama-server -m models/Qwen3-0.6B-Q4_K_M.gguf --port 8081 -c 8192 --jinja -np 1 &

gridwise                                  # then open http://127.0.0.1:8000
```

Set `GRIDWISE_LLM_URL` to use a bigger model, on your computer or anywhere else that speaks the same way as OpenAI's.

<details>
<summary><b>How it works</b></summary>

- **Finding the page:** 12 manuals are cut into 44 pieces. It looks for them by the words in the question and by what the question means (BM25 and MiniLM embeddings), then combines the two. If nothing's close, it stops there and never bothers the model.
- **Writing the answer:** Qwen3 0.6B through llama.cpp, one word at a time. Tables are turned into sentences first, because a model this small can't follow a grid.
- **Checking it** (`guard.py`): each sentence against the page it came from, and every number exactly.
- **Doing jobs** (`agent.py`): it has six things it can look up or write down, and gets five goes. A job it writes stays "waiting" until somebody approves it.
- **Marking it** (`evals/golden.yaml`): the build fails if a score drops.
- **The attacks** (`traps/`): `python -m traps.try_it none` tries them on the model, and `traps.yml` does it on GitHub.

</details>

## Good to know

- The model is one of the smallest there is, on purpose. It's what's around it that makes it safe to use, and that part works with any model.
- Checking a sentence against a page catches made-up numbers and answers about something else. A sentence that uses the right words to say the wrong thing can still get through.
- I taught a filter to spot attacks and left it out. It missed most of the kinds it hadn't seen, and it threw away 4 to 7 of the 11 real manuals, because safety manuals are full of orders.
- 62 attacks on one model, once each, is enough to find a hole. It isn't enough to say there aren't any others.
- It's for one person at a time and there's no sign-in.

## Checking it

`pytest` runs the tests with a pretend model, and `node --test traps/*.test.mjs` checks the attack page. GitHub also runs the 30 questions on the real model and clicks through every page while it answers.

## Licences

The code is MIT. The models are [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), both Apache 2.0. The attacks come from [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) by Qiusi Zhan and others, and the filter also learned from [BIPIA](https://github.com/microsoft/BIPIA) by Microsoft and [Giskard's prompt injections](https://github.com/Giskard-AI/prompt-injections), all MIT. The lettering is Stardos Stencil and Assistant, SIL Open Font License.
