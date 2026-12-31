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
        if (warning.unsupported) parts.push("Choose MP4, MOV or PNG for signing.");
        if (warning.missing) parts.push("Install MAINodes requirements.txt in ComfyUI’s Python environment and restart ComfyUI.");
        if (warning.failed) parts.push("Check the signing setup.");
    }
    if (warning.omitted) parts.push("Model credentials were omitted from a signed file.");
    if (warning.sidecar) parts.push("A sidecar could not be saved.");
    const text = parts.join(" ");
    if (warning.message.textContent !== text) warning.message.textContent = text;
}

app.registerExtension({
    name: "MAINodes.Provenance",
    setup() {
        api.addEventListener("executed", report);
    },
});
