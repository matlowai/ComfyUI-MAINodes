// Run with node tests/test_provenance_ui.mjs. Exercise both extension orders
// with Snap's actual stamp wrapper and a stale provider preference.
import {readFileSync} from "node:fs";
import assert from "node:assert/strict";
import vm from "node:vm";

const source = readFileSync(new URL("../web/provenance.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
const snap = readFileSync(new URL("../web/snap_view.js", import.meta.url), "utf8");
const hook = snap.slice(snap.indexOf("const queuePrompt = api.queuePrompt.bind(api)"), snap.indexOf("view = createView({ onSwitch:"));
assert.ok(hook.includes("snap_job"));
for (const snapFirst of [true, false]) {
    const calls = [];
    let id, extension, shown = 0;
    const api = {
        fetchApi(route, options) { calls.push(JSON.parse(options.body)); return Promise.resolve({}); },
        queuePrompt(number, data) { return api.fetchApi("/prompt", {method:"POST",body:JSON.stringify(data)}); },
        addEventListener() {},
    };
    const app = {registerExtension(e) {extension=e;},extensionManager:{setting:{
        get(k) {return k.endsWith(".Provider") ? "Test Provider" : true;},
        set() {return new Promise(()=>{});},
    }}};
    const context = vm.createContext({app,api,J:{sending:()=>id,sent(){}},T:{queuedRun(){}},
        I:{pin:x=>x},MD:{mark:x=>x},queueMicrotask,console,document:{createElement(){shown++;}}});
    const installSnap = () => vm.runInContext("(()=>{"+hook+"})()",context);
    if (snapFirst) installSnap();
    vm.runInContext(source,context);
    const originalQueue = api.queuePrompt;
    extension.setup();
    assert.equal(api.queuePrompt, originalQueue);
    // Only the signing switch is watched. Other nodes and widgets are left alone.
    const other = {comfyClass:"SaveVideo",widgets:[{name:"signing",value:"off",options:{values:["on","off"]}},{name:"provider",value:""}]};
    extension.nodeCreated(other);
    assert.equal(other.widgets[0].callback, undefined);
    assert.equal(other.widgets[1].value, "");
    assert.equal(extension.settings, undefined);
    if (!snapFirst) installSnap();
    const make = (kind, provider) => ({workflow:{privacy:true},output:{s:{class_type:kind,inputs:{seed:3,provider}}}});
    const first=make("MAIVideoOut","");
    id="a";const a=api.queuePrompt(0,first);
    id="b";const b=api.queuePrompt(0,make("MAIImageOut","Explicit"));
    id="c";const c=api.queuePrompt(0,make("SaveVideo",""));
    assert.equal(calls.length,3);
    await Promise.all([a,b,c]);
    assert.deepEqual(calls.map(p=>p.extra_data.snap_job),["a","b","c"]);
    assert.deepEqual(calls.map(p=>p.output.s.inputs.provider),["","Explicit",""]);
    assert.equal(first.output.s.inputs.provider,"");
    assert.ok(calls.every(p=>p.workflow.privacy && p.output.s.inputs.seed===3));
    assert.equal(shown,0);
    app.extensionManager.setting.get=()=>{throw Error("settings unavailable");};
    id="d";await api.queuePrompt(0,first);
    assert.equal(calls[3].extra_data.snap_job,"d");
}
console.log("PASS both Snap wrapper orders, simultaneous queues, explicit value, core graph and unavailable settings");

let report, dismiss, message, panels = 0;
const host = {prepend() { panels++; }};
vm.runInNewContext(source, {
    app: {registerExtension(extension) { extension.setup(); }},
    api: {addEventListener(name, fn) { report = fn; }},
    document: {
        getElementById() { return host; },
        createElement(tag) {
            if (tag === "span") return message = {};
            if (tag === "button") return dismiss = {style: {}};
            return {style:{}, setAttribute(){}, append(){}, remove(){panels--;}};
        },
    },
});
let id = 0;
function notify(...items) {
    report({detail:{node:"save",prompt_id:String(++id),output:{mai_provenance:items}}});
}
const skipped = {signed:false, skipped:true, index:1};
for (let i=0;i<100;i++) {
    notify(skipped);
    notify({signed:true, unknown:["provider"]});
}
assert.equal(panels,0);
for (let i=0;i<100;i++) notify(skipped, {signed:false,reason:"ModuleNotFoundError",index:2});
assert.equal(panels,1);
assert.match(message.textContent,/Saved unsigned/);
assert.match(message.textContent,/requirements\.txt/);
notify({signed:false,reason:"unsupported container"});
notify({signed:true,ingredients_omitted:true});
notify({...skipped,sidecar_error:true});
assert.equal(panels,1);
for (const term of ["MP4", "requirements.txt", "omitted", "sidecar"]) assert.ok(message.textContent.includes(term));
dismiss.onclick();
assert.equal(panels,0);
notify(skipped);
assert.equal(panels,0);
notify({signed:false,index:1});
assert.equal(panels,1);
assert.match(message.textContent,/Check the signing setup/);
assert.doesNotMatch(message.textContent,/sidecar|requirements/);
console.log("PASS quiet success and deliberate skips, batch warnings, dismissal and later failures");
