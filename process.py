import json
import os
import base64
import math
from multiprocessing import Process
from openai import OpenAI
from tqdm import tqdm
from PIL import Image

# ---------------- CONFIG ----------------
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
IMAGE_DIR = "/home/storage/andy/yasser_ocr/image_boxes"
JSON_DATA_PATH = "/home/storage/andy/yasser_ocr/flattened_boxes_with_id.json"
OUTPUT_ROOT = "/home/storage/andy/yasser_ocr/outputs"

VLLM_ENDPOINTS = [
    "http://localhost:8000/v1",  # GPU 0
    "http://localhost:8001/v1",  # GPU 1
    "http://localhost:8002/v1",  # GPU 2
    "http://localhost:8003/v1",  # GPU 3
]

PROMPT = "Describe this image in detail."
# ---------------------------------------


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def shard_data(data, num_shards):
    shard_size = math.ceil(len(data) / num_shards)
    return [
        data[i * shard_size : (i + 1) * shard_size]
        for i in range(num_shards)
    ]


def worker(shard_id, shard, endpoint):
    client = OpenAI(api_key="EMPTY", base_url=endpoint)
    out_dir = OUTPUT_ROOT
    os.makedirs(out_dir, exist_ok=True)

    for idx, item in enumerate(tqdm(shard, desc=f"GPU{shard_id}", position=shard_id)):
        example_id = item.get("example_id", f"{shard_id}_{idx}")
        image_path = os.path.join(IMAGE_DIR, item["overlay_image"])
        
        pil_image = Image.open(image_path)
        try:
            img_b64 = encode_image(image_path)
            PROMPT = f"""
You are given an image with a bounding box highlighting a region of {item['expression'].replace('_', ' ')}.
The coordinates of the box are (x_min, y_min, x_max, y_max) = {tuple(item['bbox'])}.
The whole image size is (w, h) = {tuple(pil_image.size)}.

TASK
Look ONLY inside the bounding box and decide if synthetic handwriting can be realistically and legibly added.
If suitable, ALSO estimate:
- rotation angle for the writing (rotation_deg)
- a good START POINT to begin writing (start_point) in IMAGE PIXELS

STEP 1 — FIND THE MAIN WRITING SURFACE (inside the box)
Identify the “main writing surface” = the largest clearly writable area (usually a sheet/page/sticky note).
All later checks (blocking, color, font size, rotation, start point) must be based on THIS main writing surface,
not on the whole box background.

ALLOWED BACKGROUNDS
- Notebook lines / grid / dot-grid are OK.
- Spiral binding / rings are OK if they stay on the edge of the page (like a notebook).

NOT ALLOWED
- Printed words, logos, labels, illustrations on the writing surface (these compete with handwriting).

BLOCKING RULE (SIMPLE, WORKS FOR NOTEBOOKS)
Treat anything covering the main writing surface as “blocking” (pens, clips, hands, rings, hardware).
The surface is suitable ONLY if:
- The CENTER of the main writing surface is clean (no blocking in the middle).
- Blocking is mostly along the edge (binding/rings/clips can be OK only if edge-only).
- Enough blank area remains to write 2–4 words.

Make it UNSUITABLE if ANY is true:
- Blocking touches the middle of the main writing surface.
- Blocking is large (roughly >15% of the main writing surface).
- Not enough blank space remains for 2–4 words.

GEOMETRY / LIGHTING / PERSPECTIVE (main writing surface only)
Suitable=true only if:
- Surface is mostly flat (minor warp ok; NOT sharply folded/rolled/heavily crumpled).
- One consistent orientation works (not extreme perspective).
- Lighting is readable (no strong glare/reflections or heavy shadow bands).

ROTATION ESTIMATION (main writing surface only)
Estimate the handwriting baseline tilt vs image horizontal:
- rotation_deg is a number in [-90, 90]
- Positive = clockwise, Negative = counterclockwise
- Use the page edges or notebook lines to estimate
- If not clear/consistent, output rotation_deg as NaN

FONT SIZE (when suitable)
font_size_px = integer for legible handwriting on the main writing surface.
Heuristic: ~6–12% of the main writing surface height (typically 12–64 px).

START POINT ESTIMATION (when suitable)
Output start_point = [x, y] in ABSOLUTE IMAGE PIXELS for where to begin writing.
Interpretation:
- start_point is the TOP-LEFT point where the first character should start (like a text cursor).
Rules:
- start_point MUST be inside the GIVEN bounding box AND inside the MAIN writing surface.
- Choose a clean, unobstructed area (avoid bindings/clips/holes/edges; avoid glare/shadows).
- Keep a safety margin from the main surface edges: about 5–10% of the main surface size.
- Make sure there is room to write to the RIGHT and DOWN from start_point:
  * clear width to the right >= 8 * font_size_px
  * clear height downward >= 2 * font_size_px

SURFACE COLOR
surface_color = dominant visible color of the MAIN writing surface (e.g., "white", "yellow", "light blue").

OUTPUT (JSON ONLY — no extra text)
If suitable:
{{
  "suitable": true,
  "font_size_px": 16,
  "surface_color": "white",
  "rotation_deg": 0,
  "start_point": [100, 200]
}}

If not suitable:
{{
  "suitable": false,
  "reason": "One clear, specific reason tied to the rules above.",
  "rotation_deg": NaN,
  "start_point": [NaN, NaN]
}}

STRICT OUTPUT RULES
- Output JSON only.
- Analyze only the boxed region.
- Do not add any extra keys beyond those shown.
"""


            response = client.chat.completions.create(
                model=MODEL_ID,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_b64}"
                            }
                        }
                    ]
                }],
                temperature=0.0,
            )

            out_path = os.path.join(out_dir, f"{example_id}.json")
            with open(out_path, "w") as f:
                json.dump({
                    "example_id": example_id,
                    "image": item["overlay_image"],
                    "response": response.choices[0].message.content,
                }, f, ensure_ascii=False)

        except Exception as e:
            with open(os.path.join("/home/storage/andy/yasser_ocr/errors", f"{example_id}.error.json"), "w") as f:
                json.dump({"error": str(e)}, f)


def main():
    with open(JSON_DATA_PATH) as f:
        data = json.load(f)

    shards = shard_data(data, len(VLLM_ENDPOINTS))

    procs = []
    for shard_id, (shard, endpoint) in enumerate(zip(shards, VLLM_ENDPOINTS)):
        p = Process(target=worker, args=(shard_id, shard, endpoint))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
