# California's AI labelling law and the signed save nodes

*As of 31 December 2026. This is our plain-language reading, not legal advice. We worked from law-firm summaries, so check the
[official text](https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml?division=8.&chapter=25.&lawCode=BPC) (Business and Professions Code, section 22757 and following) before you rely on it.*

## The short version

- California's AI Transparency Act wants AI-made pictures, video and sound to carry a **hidden label** that says so.
- **MAI Video Out** and **MAI Image Out** write that label into the file and sign it. It is on by default, runs on your computer, and needs no account.
- The duties fall on people who **provide** an AI system in California and, from **January 1, 2027**, on sites that offer models for download and on large
  platforms. We found no source that puts a duty on someone who only makes and shares a clip. Labelling is still a good habit, and platforms will start reading these labels.
- If you run a service, sell access, or publish a model or an app that people in California can use, the law may cover **you**. Using these nodes does not by itself make you
  compliant. Ask a lawyer.

## What the law asks for

| since / from | who | what |
|---|---|---|
| August 2, 2026 | providers of generative AI systems that are publicly accessible in California | put a hidden ("latent") disclosure in what the system makes, and offer a free way to check it |
| September 30, 2026 | the same | SB 1000 removed the old limit of one million monthly users, so small providers count too, and added "created or altered" to the label |
| January 1, 2027 | sites that offer source code or model weights of a generative AI system for download to California residents, paid or free | must not *knowingly* offer a system that does not place the required disclosures |
| January 1, 2027 | large platforms (social media, file sharing, mass messaging, search; over two million monthly users) | find the origin data in a file and show it to people |
| January 1, 2028 | makers of cameras and phones | offer origin data in what they capture |

Sources: [LCW on SB 1000](https://www.lcwlegal.com/news/sb-1000-expands-and-revises-california-ai-transparency-requirements/),
[Mayer Brown on AB 853](https://www.mayerbrown.com/en/insights/publications/2025/10/new-obligations-under-the-california-ai-transparency-act-and-companion-chatbot-law-add-to-the-compliance-list) (written before SB 1000),
[Verystep on the label's five fields](https://verystep.com/guides/sb942-five-latent-disclosure-fields/).

## What the save nodes write

| the label should say | in the file | where it comes from |
|---|---|---|
| who provides the AI system | `provider` | you type it; blank is recorded as `unknown` |
| the system's name and version | `system` | you type `system_version`, or the node reads the model's file name from the graph |
| when it was made | `time` | your computer's clock |
| a unique ID | `id` | new for every save |
| made or altered by AI | `action` | `ai_action`: generated, altered, or auto |

It is stored as [C2PA Content Credentials](https://c2pa.org/), the industry standard for this, together with the standard "made by AI" mark that other tools read. Prompts and
folder paths are not part of the label. (The workflow that ComfyUI embeds in a file is separate; turn off `embed_workflow` to leave it out.)

## How to use them

1. End your workflow with **MAI Video Out** (or **MAI Video Out (VIDEO, signed)** in place of ComfyUI's Save Video) or **MAI Image Out** (in place of Save Image).
   Our example workflows already do.
2. Type the **provider** and **system_version**, for example `MiniMax` / `MiniMax H3`, `Sand.ai` / `MAGI-2`, `Ideogram` / `Ideogram 4.6`. Add LoRAs if you used them. Change these when you load another model.
3. Leave **ai_action** on `auto` for something generated from scratch. Pick `altered` if AI changed existing footage. Pick `non_generative` only for a plain trim or copy; it adds no label.
4. Save MP4, MOV or PNG. WebM and MKV stay unsigned.
5. Check the file in [MATLOWAI Verify](https://huggingface.co/spaces/MATLOWAI/verify), or with `c2patool yourfile.mp4`.

## What it does not do

- **The label can be lost.** Re-encoding, screen recording and many upload sites remove it. There is no invisible watermark. The law asks for a label that is hard to remove
  where that is technically feasible, and we do not claim this meets that on its own.
- **It does not prove which model ran.** Provider and model are what you typed or what the graph says.
- **The signature is your installation's own key**, so checkers show the signer as untrusted. The file can still be checked for changes.
- **Other save nodes are not covered.** ComfyUI's own Save Video and Save Image do not add this label.

Settings, keys and troubleshooting: [Signed saves](../README.md#signed-saves).
