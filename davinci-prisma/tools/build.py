#!/usr/bin/env python3
"""Build Prisma for DaVinci Resolve.

One parameter list -> three deliverables, so they never drift apart:
  dist/Prisma.fuse     Fusion Fuse (GPU, DVIPComputeNode), Fusion page
  dist/Prisma.dctl     Resolve DCTL, Color page (ResolveFX DCTL)
  dist/Prisma.setting  Edit/Cut page effect template that wraps the Fuse

Usage:  python3 tools/build.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DIST = ROOT / "dist"
BUILD = ROOT / "build"

VERSION = "1.0.0"
MODES = ["Split Prism", "Facet Prism", "Fluted Glass", "Liquid Glass"]

# kind: combo | point | angle | float | int | check | group
# field: PrismaParams field; modes: modes where the control is shown (Fuse)
PARAMS = [
    dict(id="Mode", label="Mode", kind="combo", default=0, field="mode", options=MODES),
    dict(id="Center", label="Center", kind="point", default=(0.5, 0.5), field=("cx", "cy")),
    dict(id="Angle", label="Angle", kind="angle", default=0.0, min=-180.0, max=180.0, field="angle"),
    dict(id="Offset", label="Ghost Offset", kind="float", default=0.08, min=0.0, max=0.5, field="offset", modes=[0, 1]),
    dict(id="GhostOpacity", label="Ghost Opacity", kind="float", default=0.8, min=0.0, max=1.0, field="ghost", modes=[0, 1]),
    dict(id="Softness", label="Edge Softness", kind="float", default=0.004, min=0.0, max=0.1, field="softness", modes=[0, 1]),
    dict(id="Mirror", label="Mirror Ghost", kind="check", default=0, field="mirror", modes=[0]),
    dict(id="Facets", label="Facets", kind="int", default=6, min=2, max=16, field="facets", modes=[1]),
    dict(id="ClearRadius", label="Clear Center", kind="float", default=0.12, min=0.0, max=0.5, field="clearRadius", modes=[1]),
    dict(id="RibWidth", label="Rib Width", kind="float", default=0.06, min=0.005, max=0.3, field="ribWidth", modes=[2]),
    dict(id="GlassScale", label="Glass Scale", kind="float", default=3.0, min=0.2, max=20.0, field="glassScale", modes=[3]),
    dict(id="Strength", label="Refraction", kind="float", default=0.5, min=0.0, max=2.0, field="strength", modes=[2, 3]),

    dict(id="DispersionGroup", label="Dispersion", kind="group", count=4),
    dict(id="Dispersion", label="Dispersion", kind="float", default=0.5, min=0.0, max=2.0, field="dispersion"),
    dict(id="Samples", label="Spectral Samples", kind="int", default=9, min=3, max=24, field="samples"),
    dict(id="Rainbow", label="Edge Rainbow", kind="float", default=0.3, min=0.0, max=3.0, field="rainbow"),
    dict(id="RainbowWidth", label="Rainbow Width", kind="float", default=0.015, min=0.001, max=0.1, field="rainbowWidth"),

    dict(id="FlareGroup", label="Lens Flare", kind="group", count=6),
    dict(id="Flare", label="Flare Amount", kind="float", default=0.0, min=0.0, max=5.0, field="flare"),
    dict(id="Threshold", label="Flare Threshold", kind="float", default=0.8, min=0.0, max=4.0, field="threshold"),
    dict(id="Ghosts", label="Flare Ghosts", kind="int", default=4, min=0, max=8, field="ghosts"),
    dict(id="GhostSpacing", label="Ghost Spacing", kind="float", default=0.38, min=0.0, max=1.0, field="ghostSpacing"),
    dict(id="Halo", label="Halo", kind="float", default=0.3, min=0.0, max=3.0, field="halo"),
    dict(id="HaloRadius", label="Halo Radius", kind="float", default=0.45, min=0.0, max=1.5, field="haloRadius"),

    dict(id="Mix", label="Mix", kind="float", default=1.0, min=0.0, max=1.0, field="mixAmount"),
]

INT_FIELDS = {"mode", "facets", "samples", "ghosts"}


def controls():
    return [p for p in PARAMS if p["kind"] != "group"]


def kernel_fields():
    out = []
    for p in controls():
        f = p["field"]
        out.extend(f if isinstance(f, tuple) else [f])
    return out


def fmt(v):
    if isinstance(v, float):
        s = repr(v)
        return s
    return str(v)


# ----------------------------------------------------------------- kernel ---
def kernel_param_block():
    lines = []
    for f in kernel_fields():
        lines.append(f"  {'int  ' if f in INT_FIELDS else 'float'} {f};")
    lines.append("  int   width;")
    lines.append("  int   height;")
    return "\n".join(lines)


def kernel_copy(src):
    return "\n".join(f"    P.{f} = {src}->{f};" for f in kernel_fields())


FUSE_KERNEL_PRELUDE = r"""
#define PRISMA_F3(a, b, c) to_float3((a), (b), (c))
#define PRISMA_TEXPARAMS __TEXTURE2D__ src
#define PRISMA_TEXARGS src

__DEVICE__ float3 prisma_fetch(__TEXTURE2D__ src, float x, float y, float W, float H)
{
    float4 c = _tex2DVecN(src, (x + 0.5f) / W, (y + 0.5f) / H, 15);
    return to_float3(c.x, c.y, c.z);
}
"""


def fuse_kernel(core):
    return (
        FUSE_KERNEL_PRELUDE
        + "\n" + core + "\n"
        + "__KERNEL__ void PrismaKernel(__CONSTANTREF__ PrismaKParams *params, __TEXTURE2D__ src, __TEXTURE2D_WRITE__ dst)\n"
        + "{\n"
        + "  DEFINE_KERNEL_ITERATORS_XY(x, y);\n"
        + "  if (x < params->width && y < params->height)\n"
        + "  {\n"
        + "    PrismaParams P;\n"
        + kernel_copy("params") + "\n"
        + "    P.W = (float)params->width;\n"
        + "    P.H = (float)params->height;\n"
        + "    float3 c = prisma_process(src, (float)x, (float)y, P);\n"
        + "    float4 o = _tex2DVecN(src, ((float)x + 0.5f) / P.W, ((float)y + 0.5f) / P.H, 15);\n"
        + "    _tex2DVec4Write(dst, x, y, to_float4(c.x, c.y, c.z, o.w));\n"
        + "  }\n"
        + "}\n"
    )


# ------------------------------------------------------------------- fuse ---
def lua_input(p):
    v = "In" + p["id"]
    k = p["kind"]
    if k == "combo":
        opts = "".join(f'\n    {{ CCS_AddString = "{o}", }},' for o in p["options"])
        return (f'  {v} = self:AddInput("{p["label"]}", "{p["id"]}", {{\n'
                f'    LINKID_DataType = "Number",\n    INPID_InputControl = "ComboControl",\n'
                f'    INP_Default = {p["default"]},\n    INP_Integer = true,\n    INP_DoNotifyChanged = true,{opts}\n  }})')
    if k == "point":
        x, y = p["default"]
        return (f'  {v} = self:AddInput("{p["label"]}", "{p["id"]}", {{\n'
                f'    LINKID_DataType = "Point",\n    INPID_InputControl = "OffsetControl",\n'
                f'    INPID_PreviewControl = "CrosshairControl",\n'
                f'    INP_DefaultX = {x},\n    INP_DefaultY = {y},\n  }})')
    if k == "angle":
        return (f'  {v} = self:AddInput("{p["label"]}", "{p["id"]}", {{\n'
                f'    LINKID_DataType = "Number",\n    INPID_InputControl = "ScrewControl",\n'
                f'    INP_Default = {fmt(p["default"])},\n    INP_MinScale = {fmt(p["min"])},\n    INP_MaxScale = {fmt(p["max"])},\n  }})')
    if k == "check":
        return (f'  {v} = self:AddInput("{p["label"]}", "{p["id"]}", {{\n'
                f'    LINKID_DataType = "Number",\n    INPID_InputControl = "CheckboxControl",\n'
                f'    INP_Integer = true,\n    INP_Default = {p["default"]},\n  }})')
    if k == "int":
        return (f'  {v} = self:AddInput("{p["label"]}", "{p["id"]}", {{\n'
                f'    LINKID_DataType = "Number",\n    INPID_InputControl = "SliderControl",\n'
                f'    INP_Integer = true,\n    INP_Default = {p["default"]},\n'
                f'    INP_MinScale = {p["min"]},\n    INP_MaxScale = {p["max"]},\n'
                f'    INP_MinAllowed = {p["min"]},\n    INP_MaxAllowed = {p["max"]},\n  }})')
    if k == "float":
        return (f'  {v} = self:AddInput("{p["label"]}", "{p["id"]}", {{\n'
                f'    LINKID_DataType = "Number",\n    INPID_InputControl = "SliderControl",\n'
                f'    INP_Default = {fmt(p["default"])},\n'
                f'    INP_MinScale = {fmt(p["min"])},\n    INP_MaxScale = {fmt(p["max"])},\n'
                f'    INP_MinAllowed = {fmt(p["min"])},\n  }})')
    if k == "group":
        return (f'  self:AddInput("{p["label"]}", "{p["id"]}", {{\n'
                f'    LINKID_DataType = "Text",\n    INPID_InputControl = "LabelControl",\n'
                f'    INP_External = false,\n    INP_Passive = true,\n'
                f'    LBLC_DropDownButton = true,\n    LBLC_NumInputs = {p["count"]},\n  }})')
    raise ValueError(k)


def lua_assign(p):
    v = "In" + p["id"]
    k = p["kind"]
    if k == "point":
        return (f"  local center = {v}:GetValue(req)\n"
                f"  params.cx = center.X * src.Width\n"
                f"  params.cy = center.Y * src.Height")
    if k == "angle":
        return f"  params.{p['field']} = math.rad({v}:GetValue(req).Value)"
    if p["field"] in INT_FIELDS:
        return f"  params.{p['field']} = math.floor({v}:GetValue(req).Value + 0.5)"
    return f"  params.{p['field']} = {v}:GetValue(req).Value"


def fuse(core):
    kernel = fuse_kernel(core)
    assert "]==]" not in kernel
    inputs = "\n\n".join(lua_input(p) for p in PARAMS)
    vis = ",\n".join(
        f"  {{ In{p['id']}, {{ {', '.join(str(m) for m in p['modes'])} }} }}"
        for p in controls() if "modes" in p)
    assigns = "\n".join(lua_assign(p) for p in controls())
    return f'''--[[
  Prisma v{VERSION} — prisms, refractions and lens flares for DaVinci Resolve / Fusion.
  GPU Fuse (DVIPComputeNode: CUDA / OpenCL / Metal).

  Generated by tools/build.py from src/prisma_core.h — edit those, not this file.

  Install: copy this file to the Fusion "Fuses" folder and restart Resolve.
    macOS   ~/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Fuses/
    Windows %APPDATA%\\Blackmagic Design\\DaVinci Resolve\\Support\\Fusion\\Fuses\\
    Linux   ~/.local/share/DaVinciResolve/Fusion/Fuses/
]]--

FuRegisterClass("Prisma", CT_Tool, {{
  REGS_Name = "Prisma",
  REGS_Category = "Fuses\\\\Prisma",
  REGS_OpIconString = "Prsm",
  REGS_OpDescription = "Prisms, refractions and lens flares",
  REGS_Company = "Prisma",
  REG_NoObjMatCtrls = true,
  REG_NoMotionBlurCtrls = true,
  REG_Version = {VERSION.replace(".", "")},
}})

PrismaKParams = [==[
{kernel_param_block()}
]==]

PrismaKernel = [==[
{kernel}
]==]

function Create()
{inputs}

  InImage = self:AddInput("Input", "Input", {{
    LINKID_DataType = "Image",
    LINK_Main = 1,
    INP_AcceptsGPUImages = true,
  }})

  OutImage = self:AddOutput("Output", "Output", {{
    LINKID_DataType = "Image",
    LINK_Main = 1,
  }})
end

-- Controls shown per mode (0 Split, 1 Facets, 2 Fluted, 3 Glass)
local function ModeVisibility()
  return {{
{vis}
  }}
end

function NotifyChanged(inp, param, time)
  if inp == InMode and param ~= nil then
    local mode = math.floor(param.Value + 0.5)
    for _, entry in ipairs(ModeVisibility()) do
      local show = false
      for _, m in ipairs(entry[2]) do
        if m == mode then show = true end
      end
      entry[1]:SetAttrs({{ IC_Visible = show }})
    end
  end
end

function Process(req)
  local src = InImage:GetValue(req)
  if src == nil then
    return
  end

  if req:IsPreCalc() then
    OutImage:Set(req, Image({{ IMG_Like = src, IMG_NoData = true }}))
    return
  end

  local dst = Image({{ IMG_Like = src, IMG_DeferAlloc = true }})
  local node = DVIPComputeNode(req, "PrismaKernel", PrismaKernel, "PrismaKParams", PrismaKParams)
  if not node then
    print("Prisma: could not create the GPU compute node")
    OutImage:Set(req, src)
    return
  end

  local params = node:GetParamBlock(PrismaKParams)
{assigns}
  params.width = src.Width
  params.height = src.Height
  node:SetParamBlock(params)

  node:AddSampler("RowSampler", TEX_FILTER_MODE_LINEAR, TEX_ADDRESS_MODE_CLAMP, TEX_NORMALIZED_COORDS_TRUE)
  node:AddInput("src", src)
  node:AddOutput("dst", dst)

  local ok = node:RunSession(req)
  if not ok then
    dst = nil
    dump(node:GetErrorLog())
  end

  OutImage:Set(req, dst)
end
'''


# ------------------------------------------------------------------- dctl ---
DCTL_PRELUDE = r"""
#define PRISMA_F3(a, b, c) make_float3((a), (b), (c))
#define PRISMA_TEXPARAMS __TEXTURE__ texR, __TEXTURE__ texG, __TEXTURE__ texB
#define PRISMA_TEXARGS texR, texG, texB

// Bilinear fetch; x right, y UP (Resolve rows run top to bottom, so flip).
__DEVICE__ float3 prisma_fetch(__TEXTURE__ texR, __TEXTURE__ texG, __TEXTURE__ texB, float x, float y, float W, float H)
{
    float fx = _fminf(_fmaxf(x, 0.0f), W - 1.0f);
    float fy = _fminf(_fmaxf((H - 1.0f) - y, 0.0f), H - 1.0f);
    int x0 = (int)_floor(fx);
    int y0 = (int)_floor(fy);
    int x1 = x0 + 1; if (x1 > (int)W - 1) x1 = (int)W - 1;
    int y1 = y0 + 1; if (y1 > (int)H - 1) y1 = (int)H - 1;
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;
    float r = _tex2D(texR, x0, y0) * w00 + _tex2D(texR, x1, y0) * w10 + _tex2D(texR, x0, y1) * w01 + _tex2D(texR, x1, y1) * w11;
    float g = _tex2D(texG, x0, y0) * w00 + _tex2D(texG, x1, y0) * w10 + _tex2D(texG, x0, y1) * w01 + _tex2D(texG, x1, y1) * w11;
    float b = _tex2D(texB, x0, y0) * w00 + _tex2D(texB, x1, y0) * w10 + _tex2D(texB, x0, y1) * w01 + _tex2D(texB, x1, y1) * w11;
    return make_float3(r, g, b);
}
"""


def dctl_label(s):
    return s  # DCTL labels are bare tokens; keep them ASCII, no commas/parens


def dctl_ui(p):
    k = p["kind"]
    n = "p_" + p["id"]
    if k == "combo":
        enums = ", ".join("PRISMA_UI_" + o.upper().replace(" ", "_") for o in p["options"])
        labels = ", ".join(p["options"])
        return [f"DEFINE_UI_PARAMS({n}, {dctl_label(p['label'])}, DCTLUI_COMBO_BOX, {p['default']}, {{ {enums} }}, {{ {labels} }})"]
    if k == "point":
        x, y = p["default"]
        return [f"DEFINE_UI_PARAMS(p_CenterX, Center X, DCTLUI_SLIDER_FLOAT, {x}, 0.0, 1.0, 0.001)",
                f"DEFINE_UI_PARAMS(p_CenterY, Center Y, DCTLUI_SLIDER_FLOAT, {y}, 0.0, 1.0, 0.001)"]
    if k in ("float", "angle"):
        step = 0.1 if k == "angle" else 0.001
        return [f"DEFINE_UI_PARAMS({n}, {dctl_label(p['label'])}, DCTLUI_SLIDER_FLOAT, {fmt(float(p['default']))}, {fmt(float(p['min']))}, {fmt(float(p['max']))}, {step})"]
    if k == "int":
        return [f"DEFINE_UI_PARAMS({n}, {dctl_label(p['label'])}, DCTLUI_SLIDER_INT, {p['default']}, {p['min']}, {p['max']}, 1)"]
    if k == "check":
        return [f"DEFINE_UI_PARAMS({n}, {dctl_label(p['label'])}, DCTLUI_CHECK_BOX, {p['default']})"]
    raise ValueError(k)


def dctl_assign(p):
    k = p["kind"]
    n = "p_" + p["id"]
    if k == "point":
        return ["    P.cx = p_CenterX * P.W;", "    P.cy = p_CenterY * P.H;"]
    if k == "angle":
        return [f"    P.{p['field']} = {n} * (PRISMA_PI / 180.0f);"]
    if k == "check":
        return [f"    P.{p['field']} = {n} ? 1.0f : 0.0f;"]
    if p["field"] in INT_FIELDS:
        return [f"    P.{p['field']} = (int){n};"]
    return [f"    P.{p['field']} = {n};"]


def dctl(core):
    ui = "\n".join(line for p in controls() for line in dctl_ui(p))
    assigns = "\n".join(line for p in controls() for line in dctl_assign(p))
    return f"""// Prisma v{VERSION} — prisms, refractions and lens flares (DaVinci Resolve DCTL)
//
// Generated by tools/build.py from src/prisma_core.h — edit those, not this file.
//
// Install: copy to Resolve's LUT folder, restart Resolve (or "Update Lists"),
// then on the Color page add the "DCTL" ResolveFX to a node and pick Prisma.
//   macOS   /Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT
//   Windows C:\\ProgramData\\Blackmagic Design\\DaVinci Resolve\\Support\\LUT
//   Linux   /opt/resolve/LUT/
//
// Tip: put Prisma on its own node before your look so it gets graded with the image.

{ui}
{DCTL_PRELUDE}
{core}

__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, __TEXTURE__ p_TexR, __TEXTURE__ p_TexG, __TEXTURE__ p_TexB)
{{
    PrismaParams P;
    P.W = (float)p_Width;
    P.H = (float)p_Height;
{assigns}
    float px = (float)p_X;
    float py = (float)(p_Height - 1 - p_Y);
    return prisma_process(p_TexR, p_TexG, p_TexB, px, py, P);
}}
"""


# --------------------------------------------------------------- template ---
def setting():
    ins = ['\t\t\t\tMainInput1 = InstanceInput {\n\t\t\t\t\tSourceOp = "Prisma1",\n\t\t\t\t\tSource = "Input",\n\t\t\t\t},']
    for i, p in enumerate(PARAMS, start=1):
        extra = ""
        if p["kind"] == "point":
            x, y = p["default"]
            extra = f"\n\t\t\t\t\tDefaultX = {x},\n\t\t\t\t\tDefaultY = {y},"
        elif p["kind"] != "group":
            extra = f"\n\t\t\t\t\tDefault = {fmt(p['default'])},"
        ins.append(f'\t\t\t\tInput{i} = InstanceInput {{\n\t\t\t\t\tSourceOp = "Prisma1",\n'
                   f'\t\t\t\t\tSource = "{p["id"]}",\n\t\t\t\t\tName = "{p["label"]}",{extra}\n\t\t\t\t}},')
    inputs = "\n".join(ins)
    return f"""{{
	Tools = ordered() {{
		Prisma = MacroOperator {{
			CtrlWZoom = false,
			NameSet = true,
			Inputs = ordered() {{
{inputs}
			}},
			Outputs = {{
				MainOutput1 = InstanceOutput {{
					SourceOp = "Prisma1",
					Source = "Output",
				}}
			}},
			ViewInfo = GroupInfo {{ Pos = {{ 0, 0 }} }},
			Tools = ordered() {{
				Prisma1 = Fuse.Prisma {{
					CtrlWZoom = false,
					ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }},
				}},
			}},
		}},
	}},
	ActiveTool = "Prisma",
}}
"""


def main():
    core = (SRC / "prisma_core.h").read_text()
    DIST.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    (DIST / "Prisma.fuse").write_text(fuse(core))
    (DIST / "Prisma.dctl").write_text(dctl(core))
    (DIST / "Prisma.setting").write_text(setting())
    # the bare kernel + param block, for the offline test harness
    (BUILD / "fuse_kernel.inc").write_text(
        "typedef struct {\n" + kernel_param_block() + "\n} PrismaKParams;\n" + fuse_kernel(core))
    (BUILD / "fields.inc").write_text("".join(
        f"PF({'int' if f in INT_FIELDS else 'float'}, {f})\n" for f in kernel_fields()))
    dvars = []
    for p in controls():
        dvars += ["p_CenterX", "p_CenterY"] if p["kind"] == "point" else ["p_" + p["id"]]
    (BUILD / "dctl_vars.inc").write_text("".join(f"DV({v})\n" for v in dvars))
    print("built:",", ".join(str(p.relative_to(ROOT)) for p in sorted(DIST.iterdir())))


if __name__ == "__main__":
    main()
