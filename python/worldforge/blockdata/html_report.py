"""開発用ブロック属性レポート。派生値だけを単一 HTML に保存する。"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

from worldforge.blockdata.colors import oklab_to_srgb
from worldforge.blockdata.index import BlockIndex, SIDE_FACES, load_full_block_index
from worldforge.contracts.types import FACE_ORDER
from worldforge.ir.palette_resolver import (
    USAGE_LOCATIONS,
    compute_directional_accent_adjustment,
    compute_information_scalar,
    compute_mixing_compatibility,
    resolve_visual_profile,
)
from worldforge.ir.shaders import is_block_excluded
from worldforge.storage._export_utils import DEFAULT_MINECRAFT_VERSION

_ATTRIBUTES = (
    "processing_level", "pattern_regularity", "surface_roughness", "pattern_scale",
    "directionality_strength", "visual_complexity", "metallic_gloss", "border_prominence",
)


def _hex(lab: tuple[float, float, float] | None) -> str | None:
    if lab is None:
        return None
    return "#" + bytes((oklab_to_srgb(lab).clip(0, 1) * 255).round().astype("uint8")).hex().upper()


def _profile(state: str, index: BlockIndex, *, usage=None, face=None) -> dict[str, Any]:
    profile = resolve_visual_profile(state, index, usage=usage, face=face)
    assert profile is not None and profile.effective_state is not None
    return {
        "face": profile.target_face,
        "axis": dict(profile.effective_state.properties).get("axis"),
        "oklab": profile.target_oklab,
        "hex": _hex(profile.target_oklab),
        "directionality": profile.directionality_kind,
        "attributes": {key: getattr(profile, key) for key in _ATTRIBUTES},
        "information": compute_information_scalar(profile),
    }


def _mix_candidates(blocks: list[dict[str, Any]], index: BlockIndex, k: int) -> None:
    # 無向の適性は各ペアで一度だけ採点し、有向補正は上位候補ごとに求める。
    scores = {b["id"]: [] for b in blocks if not b["excluded"]}
    for a, b in combinations(scores, 2):
        result = compute_mixing_compatibility(a, b, index)
        if result.compatible:
            scores[a].append((-result.score, b, result.penalties))
            scores[b].append((-result.score, a, result.penalties))
    for block in blocks:
        base = block["id"]
        for negative_score, other, penalties in sorted(scores.get(base, []))[:k]:
            adj = compute_directional_accent_adjustment(base, other, index)
            block["mix"].append({
                "id": other,
                "score": -negative_score,
                "penalties": dict(penalties),
                "adjustment": {
                    "rest_bonus": adj.rest_bonus,
                    "salience_penalty": adj.salience_penalty,
                    "same_sub_bonus": adj.same_sub_bonus,
                    "weight_multiplier": adj.weight_multiplier,
                },
            })


def build_block_inspector_dataset(
    index: BlockIndex | None = None, *, top_mix_k: int = 8, include_excluded: bool = True
) -> dict[str, Any]:
    """既定状態の混合候補と面・用途・軸別の観察値を生成する。候補数 0 で採点を省略する。"""
    if top_mix_k < 0:
        raise ValueError("top_mix_k は 0 以上で指定してください")
    if index is None:
        index = load_full_block_index()
    blocks = []
    for rec in index._records:
        bid = rec.block_id
        excluded = is_block_excluded(bid, block_index=index)
        if excluded and not include_excluded:
            continue
        axes = rec.properties.get("axis", ())
        alpha = dict(rec.face_alpha)
        alpha["side"] = sum(alpha.get(f, 1) for f in SIDE_FACES) / len(SIDE_FACES)
        faces = {}
        for face in (*FACE_ORDER, "side"):
            lab = rec.face_oklab.get(face)
            faces[face] = {
                "hex": _hex(lab), "oklab": lab, "alpha": alpha.get(face, 1),
                "profile": _profile(bid, index, face=face),
            }
        profiles = {}
        for axis in ("auto", *axes):
            state = bid if axis == "auto" else f"{bid}[axis={axis}]"
            profiles[axis] = {u: _profile(state, index, usage=u) for u in USAGE_LOCATIONS}
        blocks.append({
            "id": bid, "name": bid.partition(":")[2].replace("_", " ").title(),
            "material": rec.material, "subMaterial": rec.sub_material, "shape": rec.shape,
            "texture": rec.texture, "degradation": rec.degradation_stage,
            "degradationKind": rec.degradation_kind, "themeAffinity": dict(rec.theme_affinity),
            "visualAttributeSource": rec.visual_attribute_source,
            "multiFace": bool(rec.face_visuals), "excluded": excluded, "tags": rec.context_tags,
            "defaults": dict(rec.default_properties), "translucent": rec.translucent,
            "faces": faces, "profiles": profiles, "mix": [],
        })
    if top_mix_k:
        _mix_candidates(blocks, index, top_mix_k)
    return {"version": index.version, "representative": index.is_representative, "blocks": blocks}


def render_block_attribute_html(dataset: Mapping[str, Any]) -> str:
    """build_block_inspector_dataset の結果を外部参照のない HTML に埋め込む。"""
    data = json.dumps(dict(dataset), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return _HTML.replace("__DATA__", data.replace("<", r"\u003c"))


def generate_block_attribute_report(
    output_path: str | Path | None = None, *, version: str = DEFAULT_MINECRAFT_VERSION,
    index: BlockIndex | None = None, top_mix_k: int = 8,
) -> Path:
    """指定先（省略時は作業ディレクトリの .wf-cache/reports）へ上書きし、パスを返す。"""
    if index is None:
        index = load_full_block_index(version)
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", index.version)
    path = Path(output_path) if output_path is not None else Path(
        f".wf-cache/reports/block_attributes_{slug}.html"
    )
    dataset = build_block_inspector_dataset(index, top_mix_k=top_mix_k)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_block_attribute_html(dataset), encoding="utf-8")
    return path


_HTML = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src blob:">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>World Forge | ブロック属性</title>
<style>
:root{color-scheme:light dark;--bg:#f2f4f6;--panel:white;--ink:#16252c;--muted:#526674;--line:#d9e1e5;--accent:#006955}
@media(prefers-color-scheme:dark){
:root{--bg:#10171b;--panel:#192328;--ink:#eaf1f4;--muted:#a6bbc4;--line:#33454e;--accent:#73e2c1}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui}
main{max-width:1500px;margin:auto;padding:2vw}header,.row,nav,form{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,nav{justify-content:space-between}h1,h2,h3,p{margin:6px 0}h1{font-size:24px}
small,code,label,p{color:var(--muted)}strong,summary,output{color:var(--accent)}code{overflow-wrap:anywhere}
form,button,select,input,aside,details{background:var(--panel);color:inherit;border:1px solid var(--line);border-radius:8px}
form,details{padding:12px;margin:12px 0}button,input,select{padding:8px;font:inherit;max-width:100%}
select{display:block;max-width:180px}button,select,summary{cursor:pointer}button:hover,button[aria-current=true]{border-color:var(--accent)}
input[type=search]{flex:1;min-width:200px}#list{display:grid;grid-template-columns:repeat(auto-fill,minmax(215px,1fr));gap:10px;margin:12px 0}
.card{text-align:left;overflow-wrap:anywhere;padding:12px}.card b,.card small{display:block}
.strip{display:flex;margin-bottom:8px;border-radius:5px;overflow:hidden}.strip span{flex:1;height:32px}
aside{position:fixed;inset:0 0 0 auto;width:min(100%,520px);overflow:auto;padding:0 18px 24px;box-shadow:-12px 0 40px #0003}
aside header{position:sticky;top:0;background:var(--panel);z-index:1;padding:10px 0}
body:has(aside:not([hidden])) main{margin-right:520px}
@media(max-width:850px){body:has(aside:not([hidden])) main{margin:auto}}
#net{display:grid;grid-template-areas:". up . side" "west north east south" ". down . .";gap:4px;max-width:360px;margin:12px auto}
.tile{aspect-ratio:1;padding:0;display:grid;overflow:hidden}.tile>*{grid-area:1/1}
.tile img{width:100%;height:100%;object-fit:cover;object-position:top;image-rendering:pixelated}
.tile small{align-self:end;background:#000a;color:white;z-index:0}
.check{background:linear-gradient(var(--color,transparent),var(--color,transparent)),repeating-conic-gradient(#ccc 0 25%,#888 0 50%) 0/14px 14px}
.metric{display:grid;grid-template-columns:44% 1fr 76px;gap:6px;align-items:center;overflow-wrap:anywhere}
meter{width:100%}.metric code{text-align:right}h3{margin-top:20px}summary{overflow-wrap:anywhere}
</style></head><body>
<main>
<header><div><strong>WORLD FORGE　 /　 BLOCK DATA</strong><h1>ブロック属性 <small id="version"></small></h1></div>
<div><label>ローカル JAR プレビュー <input type="file" accept=".jar,.zip" id="jar"></label>
<button id="clear">解除</button><p id="status" role="status"></p></div></header>
<form id="filters">
<input id="query" type="search" placeholder="ID・表示名で検索" aria-label="ID・表示名">
<label>テーマ適性順<select id="theme"><option value="">ID 順</option></select></label>
<label>最低適性<input id="min" type="number" min="0" max="1" step=".05" value="0" disabled></label>
<label><input type="checkbox" id="multi">多面属性</label>
<label><input type="checkbox" id="axes">axis あり</label>
<label><input type="checkbox" id="excluded">既定除外も表示</label>
<button type="reset">リセット</button></form>
<nav><output id="count"></output><div><button id="prev">前へ</button> <span id="page"></span> <button id="next">次へ</button></div></nav>
<div id="list"></div></main>
<aside hidden id="drawer" aria-label="属性詳細">
<header><b id="title"></b><button id="close">閉じる ×</button></header>
<code id="identifier"></code><p id="meta"></p>
<h3>既定状態の展開図</h3><div id="net"></div><p id="preview"></p>
<div class="row"><label>使用箇所<select id="usage"></select></label>
<label>軸<select id="axis"></select></label><label>観察面<select id="face"></select></label></div>
<div id="profile"></div><details><summary>テーマ適性</summary><div id="affinity"></div></details>
<h3>S_mix ・既定状態の互換候補</h3><div id="mix"></div></aside>
<script id="dataset" type="application/json">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("dataset").textContent), blocks = data.blocks;
const byId = new Map(blocks.map(b => [b.id,b]));
const faces = ["up","down","north","south","west","east","side"];
const labels = {
 processing_level:"加工度", pattern_regularity:"規則性", surface_roughness:"粗さ", pattern_scale:"模様の大きさ",
 directionality_strength:"方向の強さ", visual_complexity:"視覚的複雑さ", metallic_gloss:"金属光沢", border_prominence:"境界の強さ",
 lightness:"明度", chroma:"彩度", material:"材質", sub_material:"副材質", complexity:"複雑さ",
 finish_correlated:"仕上げ", correlation_discount:"相関割引", roughness:"粗さ", directionality:"方向性",
 "pattern_conflict": "模様競合"
};
function add(parent,tag,text="",cls=""){
 const element=document.createElement(tag);
 element.textContent=text;
 element.className=cls;
 parent.append(element);
 return element;
}
function bars(parent,values){
 for(const [key,value] of Object.entries(values)){
  const row=add(parent,"div","","metric");
  add(row,"span",labels[key]??key).title=key;
  const meter=add(row,"meter");
  meter.max=Math.max(1,Math.abs(value));
  meter.value=Math.abs(value);
  add(row,"code",String(value));
 }
}
$("version").textContent=data.version+(data.representative?" ・代表版":"");
const fields=["material","subMaterial","shape","texture","degradation","degradationKind","visualAttributeSource"];
for(const key of fields){
 const label=add($("filters"),"label",key);
 const select=add(label,"select");
 select.id=key;
 select.add(new Option("すべて",""));
 for(const v of [...new Set(blocks.map(b=>b[key]))].filter(Boolean).sort()) select.add(new Option(v,v));
}
for(const key of new Set(blocks.flatMap(b=>Object.keys(b.themeAffinity)))) $("theme").add(new Option(key,key));
let results, page=0, current, archive;
const size=60;
function filter(){
 const q=$("query").value.trim().toLowerCase(), theme=$("theme").value;
 $("min").disabled=!theme;
 results=blocks.filter(b=>
  (!b.excluded||$("excluded").checked) && (!$("multi").checked||b.multiFace) &&
  (!$("axes").checked||Object.keys(b.profiles).length>1) &&
  (b.id.includes(q)||b.name.toLowerCase().includes(q)) &&
  fields.every(k=>!$(k).value||$(k).value===b[k]) &&
  (!theme || b.themeAffinity[theme]>=Number($("min").value)));
 if(theme) results.sort((a,b)=>b.themeAffinity[theme]-a.themeAffinity[theme]);
 showPage(0);
}
function paint(element,b,f){
 const {hex,alpha}=b.faces[f];
 element.classList.add("check");
 const opacity=Math.round(255*alpha).toString(16).padStart(2,"0");
 if(hex) element.style.setProperty("--color",hex+opacity);
 element.title=f+" ・ "+(hex??"色なし")+" ・ α "+alpha;
}
function showPage(n){
 page=n;
 $("list").replaceChildren();
 $("count").textContent=results.length+" / "+blocks.length+" 件";
 $("page").textContent=(page+1)+" / "+Math.max(1,Math.ceil(results.length/size));
 $("prev").disabled=!page;
 $("next").disabled=(page+1)*size>=results.length;
 for(const b of results.slice(page*size,(page+1)*size)){
  const card=add($("list"),"button","","card"), strip=add(card,"div","","strip");
  for(const f of faces) paint(add(strip,"span"),b,f);
  add(card,"b",b.name);
  add(card,"small",b.id);
  add(card,"small",[b.material,b.shape,b.visualAttributeSource].join(" · "));
  if(b.excluded) add(card,"strong","既定除外 ");
  if($("theme").value) add(card,"strong",$("theme").value+" "+b.themeAffinity[$("theme").value]);
  card.onclick=()=>inspect(b);
 }
}
$("filters").oninput=filter;
$("filters").onsubmit=e=>e.preventDefault();
$("filters").onreset=()=>queueMicrotask(filter);
$("prev").onclick=()=>showPage(page-1);
$("next").onclick=()=>showPage(page+1);
function inspect(b){
 current=b;
 $("drawer").hidden=false;
 $("drawer").scrollTop=0;
 $("title").textContent=b.name;
 $("identifier").textContent=b.id;
 $("meta").textContent=[...fields.map(k=>b[k]),...b.tags].filter(Boolean).join(" · ");
 $("axis").replaceChildren(...Object.keys(b.profiles).map(k=>new Option(k,k)));
 $("axis").disabled=$("axis").length===1;
 $("usage").replaceChildren(...Object.keys(b.profiles.auto).map(k=>new Option(k,k)));
 $("face").replaceChildren(...["auto",...faces].map(k=>new Option(k,k)));
 $("net").replaceChildren();
 for(const f of faces){
  const tile=add($("net"),"button","","tile");
  tile.style.gridArea=f;
  tile.dataset.face=f;
  paint(tile,b,f);
  add(tile,"small",f);
  tile.onclick=()=>{$("face").value=f; showProfile()};
 }
 showProfile();
 $("affinity").replaceChildren();
 bars($("affinity"),b.themeAffinity);
 $("mix").replaceChildren();
 if(!b.mix.length) add($("mix"),"p","候補なし");
 for(const candidate of b.mix){
  const section=add($("mix"),"details");
  add(section,"summary",candidate.score.toFixed(6)+"　"+byId.get(candidate.id).name);
  add(section,"button",candidate.id).onclick=()=>inspect(byId.get(candidate.id));
  add(section,"h4","有向補正");
  bars(section,candidate.adjustment);
  add(section,"h4","減点内訳");
  bars(section,candidate.penalties);
 }
 preview(b,archive);
}
function showProfile(){
 const f=$("face").value, direct=f!=="auto";
 const p=direct?current.faces[f].profile:current.profiles[$("axis").value][$("usage").value];
 const box=$("profile");
 box.replaceChildren();
 add(box,"h3",(direct?"既定状態":"用途別")+" ・ "+p.face+"　"+(p.axis?"axis="+p.axis:""));
 add(box,"code",(p.hex??"色なし")+"　OKLab "+(p.oklab?.join(" / ")??"—"));
 add(box,"p","方向性 "+p.directionality+"　情報量 "+p.information);
 bars(box,p.attributes);
}
$("usage").onchange=$("axis").onchange=()=>{$("face").value="auto";showProfile()};
$("face").onchange=showProfile;
$("close").onclick=()=>{$("drawer").hidden=true;current=null;preview(null,null)};
document.onkeydown=e=>{if(e.key==="Escape") $("close").click()};
filter();

// 通常の client JAR の中央ディレクトリだけを先に読み、必要な項目を遅延展開する。
function openZip(buffer){
 const view=new DataView(buffer), entries=new Map(), decoder=new TextDecoder();
 const u16=i=>view.getUint16(i,true), u32=i=>view.getUint32(i,true);
 let end=buffer.byteLength-22;
 while(end>=Math.max(0,buffer.byteLength-65557) && u32(end)!==0x06054b50) end--;
 if(end<0 || u32(end)!==0x06054b50) throw Error("ZIP 形式を確認してください");
 let pos=u32(end+16);
 for(let n=u16(end+10); n>0; n--){
  if(u32(pos)!==0x02014b50) throw Error("中央ディレクトリが不正です");
  const length=u16(pos+28);
  const key=decoder.decode(new Uint8Array(buffer,pos+46,length));
  entries.set(key,pos);
  pos+=46+length+u16(pos+30)+u16(pos+32);
 }
 return async key=>{
  const p=entries.get(key);
  if(p===undefined) return null;
  const local=u32(p+42), method=u16(p+10);
  const start=local+30+u16(local+26)+u16(local+28);
  const bytes=new Uint8Array(buffer,start,u32(p+20));
  if(method===0) return bytes;
  if(method!==8) throw Error("未対応の圧縮形式です");
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
 };
}
function resource(type,id,ext){
 const [ns,path]=id.includes(":")?id.split(":"):["minecraft",id];
 return "assets/"+ns+"/"+type+"/"+path+"."+ext;
}
function matches(condition,state){
 return Object.entries(condition).every(([k,v])=>{
  if(k==="OR") return v.some(c=>matches(c,state));
  if(k==="AND") return v.every(c=>matches(c,state));
  return String(v).split("|").includes(state[k]);
 });
}
function rotateFace(face,variant){
 for(const [axis,order] of [["x",["up","north","down","south"]],["y",["north","east","south","west"]]]){
  const i=order.indexOf(face);
  if(i>=0) face=order[(i+(variant[axis]??0)/90)%4];
 }
 return face;
}
async function textures(b,read){
 async function json(type,id){
  const bytes=await read(resource(type,id,"json"));
  return bytes?JSON.parse(new TextDecoder().decode(bytes)):null;
 }
 const state=await json("blockstates",b.id);
 const selected=[];
 for(const [key,value] of Object.entries(state?.variants??{})){
  if(!key||matches(Object.fromEntries(key.split(",").map(pair=>pair.split("="))),b.defaults)){
   selected.push(value);
   break;
  }
 }
 for(const part of state?.multipart??[]){
  if(matches(part.when??{},b.defaults)) selected.push(part.apply);
 }
 const result=new Map();
 for(const choice of selected){
  const variant=Array.isArray(choice)?choice[0]:choice;
  const seen=new Set(), refs=new Map();
  let elements;
  for(let id=variant.model;id&&!seen.has(id);){
   seen.add(id);
   const model=await json("models",id);
   if(!model) break;
   elements??=model.elements;
   for(const [key,value] of Object.entries(model.textures??{})) if(!refs.has(key)) refs.set(key,value);
   id=model.parent;
  }
  for(const element of elements??[]){
   for(const [face,info] of Object.entries(element.faces??{})){
    let id=info.texture;
    for(let n=0;id?.startsWith("#")&&n<=refs.size;n++) id=refs.get(id.slice(1));
    const target=rotateFace(face,variant);
    if(id&&!id.startsWith("#")&&!result.has(target)) result.set(target,resource("textures",id,"png"));
   }
  }
 }
 return result;
}
let generation=0;
const urls=new Map();
async function preview(b,read){
 const token=++generation;
 $("preview").textContent="";
 for(const img of $("net").querySelectorAll("img")) img.remove();
 for(const url of urls.values()) URL.revokeObjectURL(url);
 urls.clear();
 if(!read||!b) return;
 try{
  const paths=await textures(b,read);
  let count=0;
  for(const [f,path] of paths){
   if(token!==generation) return;
   const tile=[...$("net").children].find(t=>t.dataset.face===f);
   if(!tile) continue;
   if(!urls.has(path)){
    const bytes=await read(path);
    if(token!==generation) return;
    if(!bytes) continue;
    urls.set(path,URL.createObjectURL(new Blob([bytes],{type:"image/png"})));
   }
   const img=document.createElement("img");
   img.alt=f;
   img.src=urls.get(path);
   tile.prepend(img);
   count++;
  }
  $("preview").textContent="JAR ・ "+count+" / 6 面（既定状態の代表テクスチャ）";
 }catch{
  if(token===generation) $("preview").textContent="テクスチャを読み込めませんでした";
 }
}
$("jar").onchange=async()=>{
 const file=$("jar").files[0];
 archive=null;
 preview(current,null);
 $("status").textContent="";
 if(!file) return;
 try{
  const buffer=await file.arrayBuffer();
  if(file!==$("jar").files[0]) return;
  archive=openZip(buffer);
  $("status").textContent="ローカルプレビュー有効";
  preview(current,archive);
 }catch{
  $("status").textContent="JAR / ZIP を確認してください";
 }
};
$("clear").onclick=()=>{$("jar").value=""; $("jar").onchange()};
</script></body></html>
"""
