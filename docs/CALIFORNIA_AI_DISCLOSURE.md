# California's AI labelling law and the signed save nodes

*As of 31 December 2026. This is our plain-language reading, not legal advice. We worked from law-firm summaries, so check the
[official text](https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml?division=8.&chapter=25.&lawCode=BPC) (Business and Professions Code, section 22757 and following) before you rely on it.*

## The short version

- California's AI Transparency Act wants AI-made pictures, video and sound to carry a **hidden label** that says so.
- **MAI Video Out** and **MAI Image Out** write that label into the file and sign it. It is on by default, runs on your computer, and needs no account.
- The duties fall on whoever **provides** an AI system to people in California. Since September 2026 there is no minimum size, so **one person can count**. From
  **January 1, 2027** there are also duties for sites that offer models for download and for large platforms.
- **Not sure whether you count? Label it.** It costs nothing and it is already the default here.

## Does it apply to me?

The summaries we read quote the law as covering a person who "creates, codes, or otherwise produces" a generative AI system that is "publicly accessible" in California. So two
questions: did you make the system, and can the public use it? Sharing a video is not the same as giving people the system. Our reading, not settled law:

| you | covered? |
|---|---|
| run someone else's model at home and share the clips | probably not |
| run a site, bot or app that others can generate with | likely yes, however small |
| train and publish a model or a LoRA | unclear, could well be yes |
| publish nodes or workflows | unclear |

We found nothing that says whether putting together your own setup from models, LoRAs and workflows counts as "otherwise produces". If it matters to you, ask a lawyer.

## What this project does about it

MAINodes is one part of a system that somebody else puts together and runs. We do not provide that system, so the label does not name us, or a model's maker, as its provider. What we can supply
is **provenance for the parts we can see**: which model files the workflow used, where each was published if we know, when it was saved, and that AI made it. Our save nodes write and sign
that by default, and our example workflows end in them.

**If you run it for other people, you are the one to fill in `provider`**, and to sign with your own key ([how](../README.md#signed-saves)).

This is open source: anyone can swap the save node, edit the code or re-encode the file, and no node pack can prevent that. So we make labelling the easy path and are plain about its limits.
We do not claim that this is all the law requires of anyone, or that publishing a model or LoRA is free of duties (see the table above).

### What is feasible for us, and what is not

The law asks for labelling "to the extent it is technically feasible". The write-ups we read disagree on how far that reaches, and none found an exemption for open models. This is where we stand:

| | feasible here? | why |
|---|---|---|
| Sign and label a file when our code saves it | **yes, and it is on by default** | we control that step |
| Weights and LoRAs that label their own output | no | a file of numbers cannot write a label, and whoever downloads it can change it |
| Train a watermark into each model | no | it means retraining other people's large models, which is far beyond this project's budget |
| Add a watermark after rendering | not well enough | in our limited tests it added noise to quiet audio and broke sync after trimming, and the message was not always recovered. In open source the method is public, which makes it easier to remove |

So we sign. If a watermark turns up that holds up in open code without hurting the picture or sound, we will look at it again. Whether this is enough for you is a question for a lawyer.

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
[Verystep on the label's five fields](https://verystep.com/guides/sb942-five-latent-disclosure-fields/),
[Christophe Pettus on SB 1000 and open weights](https://thebuild.com/blog/sb-1000-everyone-is-a-covered-provider-now/) (August 2026, before it was signed).

## What the save nodes write

| the label should say | in the file | where it comes from |
|---|---|---|
| who provides the AI system | `provider` | whoever runs it for others types it; blank is recorded as `unknown` |
| the system's name and version | `system` | you type `system_version`, or the node reads the model's file name from the graph |
| when it was made | `time` | your computer's clock |
| a unique ID | `id` | new for every save |
| made or altered by AI | `action` | `ai_action`: generated, altered, or auto |

It is stored as [C2PA Content Credentials](https://c2pa.org/), the industry standard for this, together with the standard "made by AI" mark that other tools read. Prompts and
folder paths are not part of the label. (The workflow that ComfyUI embeds in a file is separate; turn off `embed_workflow` to leave it out.)

One more field goes beyond that list. `parts` names each model file the workflow used (base model, LoRAs, dials, text encoder, VAE) and the repository it was published in, when our
[public registry](https://huggingface.co/datasets/MATLOWAI/model-provenance) lists that file name. A copy of the list ships with the nodes, so nothing is looked up online. It is matched **by name**, which does not prove the
file is the same one, and it says what the workflow was set to use, not what ran. `parts_complete` is false if the workflow has a loader we cannot read.

**File names become public.** If a LoRA's name is private, type your own `system_version`: files that are not in the public registry are then listed as `withheld`.

## How to use them

1. End your workflow with **MAI Video Out** (or **MAI Video Out (VIDEO, signed)** in place of ComfyUI's Save Video) or **MAI Image Out** (in place of Save Image), or **MAI Audio Out** (in place of Save Audio).
   Our example workflows already do.
2. The model files are read from your workflow. Type **system_version** if you want a clearer name (`MiniMax H3 + my LoRA`), or if the console says the model is unknown. Fill in **provider** only if you
   run this for other people: that is you or your service, not the model's maker.
3. Leave **ai_action** on `auto` for something generated from scratch. Pick `altered` if AI changed existing footage. Pick `non_generative` only for a plain trim or copy; it adds no label.
4. Save MP4, MOV, PNG, WebP, FLAC, MP3 or WAV. WebM, MKV and Opus cannot be signed yet, so the nodes stop before rendering unless you turn signing off.
5. Check the file in [MATLOWAI Verify](https://huggingface.co/spaces/MATLOWAI/verify), or with `c2patool yourfile.mp4`.

## What it does not do

- **The label can be lost.** Re-encoding, screen recording and many upload sites remove it. There is no invisible watermark ([why](#what-is-feasible-for-us-and-what-is-not)). The law asks for a label that is hard to remove
  where that is technically feasible, and we do not claim this meets that on its own.
- **It does not prove which model ran.** Provider and model are what you typed or what the graph says.
- **The signature is your installation's own key**, so checkers show the signer as untrusted. The file can still be checked for changes.
- **Other save nodes are not covered.** ComfyUI's own Save Video, Save Image and Save Audio do not add this label.

## Turning it off

Each save node has a **signing** switch. Off saves the file in any format with no signature and no label. The first time you turn it off, a notice explains the method and that it is your
responsibility to determine what applies to you: whether to keep signing on and use a format that supports it, whether the ComfyUI workflow saved in the file is enough, or whether no label is
needed in your jurisdiction. Consult your own counsel. You accept the notice once. Scripts that use the API do so by sending the switch's full text, `off: I accept responsibility for labelling`.


Settings, keys and troubleshooting: [Signed saves](../README.md#signed-saves).
