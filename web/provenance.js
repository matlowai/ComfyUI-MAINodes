import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// One dismissible summary across batch jobs. Detailed statuses stay in history.
let warning;

function panel(id) {
    let host = document.getElementById("mai-disclosures");
    if (!host) {
        host = document.createElement("aside");
        host.id = "mai-disclosures";
        // Keep the lower-left panel outside ComfyUI’s right-hand toast column.
        // Small screens can overlap its z-index 9999 layer. Leave the right edge clear.
        host.style.cssText = "position:fixed;bottom:4rem;left:min(5rem,5vw);z-index:10000;width:min(24rem,80vw);max-height:50vh;overflow:auto;pointer-events:none";
        document.body.append(host);
    }
    const box = document.createElement("section");
    box.className = id;
    box.style.cssText = "pointer-events:auto;margin-top:.5rem;padding:.85rem;border-radius:.5rem;background:var(--comfy-menu-bg,#262626);color:var(--fg-color,#eee);border:1px solid #888;font:14px/1.45 sans-serif";
    host.prepend(box);
    return box;
}

function report({ detail }) {
    const items = detail?.output?.mai_provenance;
    if (!Array.isArray(items)) return;
    const failed = items.filter(item => item?.signed === false && !item.skipped);
    const sidecar = items.some(item => item?.sidecar_error);
    const omitted = items.some(item => item?.ingredients_omitted);
    if (!failed.length && !sidecar && !omitted) return;
    if (!warning) {
        const box = panel("mai-save-warning");
        box.setAttribute("role", "status");
        const message = document.createElement("span");
        const dismiss = document.createElement("button");
        dismiss.textContent = "Dismiss";
        dismiss.style.marginLeft = ".5rem";
        dismiss.onclick = () => { box.remove(); warning = undefined; };
        box.append(message, dismiss);
        warning = { message };
    }
    for (const item of failed) {
        if (item.reason === "unsupported container") warning.unsupported = true;
        else if (item.reason === "ModuleNotFoundError") warning.missing = true;
        else warning.failed = true;
    }
    warning.sidecar ||= sidecar;
    warning.omitted ||= omitted;
    const parts = [];
    if (warning.unsupported || warning.missing || warning.failed) {
        parts.push("Saved unsigned. Affected renders are retained. See job history for details.");
        if (warning.unsupported) parts.push("Choose MP4, MOV, PNG, WebP, FLAC, MP3 or WAV for signing.");
        if (warning.missing) parts.push("Install MAINodes requirements.txt in ComfyUI’s Python environment and restart ComfyUI.");
        if (warning.failed) parts.push("Check the signing setup.");
    }
    if (warning.omitted) parts.push("Model credentials were omitted from a signed file.");
    if (warning.sidecar) parts.push("A sidecar could not be saved.");
    const text = parts.join(" ");
    if (warning.message.textContent !== text) warning.message.textContent = text;
}

// Turning signing off shows one notice. Accepting it is remembered for this ComfyUI user. Nothing turns signing back on.
const ON = "on", ACCEPTED = "MAINodes.UnsignedSavesAccepted";
const ABOUT = "https://github.com/matlowai/ComfyUI-MAINodes/blob/main/docs/CALIFORNIA_AI_DISCLOSURE.md";
let accepted, asking;

const signingWidget = node => node.comfyClass?.startsWith("MAI") &&
    node.widgets?.find(w => w.name === "signing" && w.options?.values?.[0] === ON);

async function hasAccepted() {
    accepted ??= await api.getSetting(ACCEPTED).then(Boolean, () => false);
    return accepted;
}

function ask() {
    asking ??= new Promise(resolve => {
        const box = document.createElement("dialog");
        box.id = "mai-signing-notice";
        box.setAttribute("aria-labelledby", "mai-signing-title");
        box.style.cssText = "max-width:35rem;padding:1.4rem 1.6rem;border-radius:.6rem;border:1px solid #888;background:var(--comfy-menu-bg,#262626);color:var(--fg-color,#eee);font:15px/1.5 sans-serif";
        const add = (tag, text, css = "", parent = box) => {
            const el = document.createElement(tag);
            el.textContent = text;
            el.style.cssText = css;
            parent.append(el);
            return el;
        };
        add("h2", "Turn off signing?", "margin:0 0 .6rem;font-size:1.25rem").id = "mai-signing-title";
        const para = (text, parent) => add("p", text, "margin:.6rem 0", parent);
        para("MAINodes signs each file on your computer with C2PA Content Credentials, an open standard. The signed label says the file was made or altered with AI, " +
            "when, and which model files the workflow used. Nothing is uploaded. It works with MP4, MOV, PNG, WebP, FLAC, MP3 and WAV.");
        para("With signing off, files are saved in any format without that label. They still carry the ComfyUI workflow if embed_workflow is on and the format can hold it.");
        para("It is your responsibility to determine what applies to you:");
        const list = add("ul", "", "margin:.3rem 0 .6rem;padding-left:1.3rem");
        for (const text of ["whether to keep signing on and use a format that supports it,",
            "whether the ComfyUI workflow saved in the file is enough, or", "whether no label is needed in your jurisdiction."]) add("li", text, "margin:.2rem 0", list);
        const last = para("Laws such as California’s AI Transparency Act may apply. This is not legal advice; consult your own counsel. ");
        const link = add("a", "More about signing and the law", "color:#7cc4ff", last);
        link.href = ABOUT;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        const row = add("div", "", "display:flex;justify-content:flex-end;flex-wrap:wrap;gap:.6rem;margin-top:1.2rem");
        const button = "padding:.5rem .9rem;border-radius:.4rem;border:1px solid #888;cursor:pointer;font:inherit;";
        const keep = add("button", "Keep signing on", button + "background:#2f6f4f;color:#fff", row);
        const off = add("button", "I understand, turn it off", button + "background:transparent;color:inherit", row);
        keep.onclick = () => box.close();
        off.onclick = () => box.close("accept");
        box.onclose = () => {
            const yes = box.returnValue === "accept";
            box.remove();
            asking = undefined;
            if (yes) {
                accepted = true;
                api.storeSetting(ACCEPTED, new Date().toISOString()).catch(() => {});
            }
            resolve(yes);
        };
        document.body.append(box);
        box.showModal();
        keep.focus();
    });
    return asking;
}

async function checkSigning(node) {
    const widget = signingWidget(node);
    if (!widget || widget.value === ON || await hasAccepted()) return;
    if (!await ask()) {
        widget.value = ON;
        node.setDirtyCanvas?.(true, true);
    }
}

app.registerExtension({
    name: "MAINodes.Provenance",
    setup() {
        api.addEventListener("executed", report);
    },
    nodeCreated(node) {
        const widget = signingWidget(node);
        if (!widget) return;
        const before = widget.callback;
        widget.callback = function (...args) {
            const result = before?.apply(this, args);
            checkSigning(node);
            return result;
        };
    },
    loadedGraphNode: checkSigning,
});
