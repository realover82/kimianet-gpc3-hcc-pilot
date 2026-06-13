#!/usr/bin/env python3
import csv
import json
import math
import shutil
import zipfile
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path("/mnt/d/ai_study_2/260326")
DL = ROOT / "tcga_lihc_download"
DOWNLOADS = DL / "downloads"
REPORT = ROOT / "report03"
SITE = REPORT / "tcga10_sim_site"
ASSETS = SITE / "assets"
OUT_PPT = REPORT / "KimiaNet_GPC3_HCC_연구결과_v2_light_21slide-v2-tcga10.pptx"
MATCHING = DL / "tcga_lihc_10_case_matching.csv"
IMG_PRED = REPORT / "감슬2.png"
IMG_CAM = REPORT / "간슬1.png"

SLIDE_W = 12192000
SLIDE_H = 6858000


def extract_gpc3(tsv_path):
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("ENSG00000147257"):
                parts = line.rstrip("\n").split("\t")
                return {
                    "gene_id": parts[0],
                    "gene_name": parts[1],
                    "unstranded_count": float(parts[3]),
                    "tpm_unstranded": float(parts[6]),
                    "fpkm_unstranded": float(parts[7]),
                    "fpkm_uq_unstranded": float(parts[8]),
                }
    raise ValueError(f"GPC3 row not found: {tsv_path}")


def load_tcga_summary():
    rows = []
    with open(MATCHING, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            tsv = DOWNLOADS / row["rna_file_name"]
            svs = DOWNLOADS / row["svs_file_name"]
            g = extract_gpc3(tsv)
            row.update(g)
            row["svs_exists"] = svs.exists()
            row["rna_exists"] = tsv.exists()
            row["svs_size_mb_actual"] = round(svs.stat().st_size / 1024 / 1024, 2) if svs.exists() else None
            rows.append(row)
    df = pd.DataFrame(rows)
    df["tpm_log2"] = (df["tpm_unstranded"].astype(float) + 1).map(lambda x: math.log2(x))
    median_tpm = df["tpm_unstranded"].median()
    df["gpc3_group"] = df["tpm_unstranded"].map(lambda x: "GPC3-high" if x >= median_tpm else "GPC3-low")
    df = df.sort_values("tpm_unstranded", ascending=False).reset_index(drop=True)
    return df


def make_plots(df):
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    colors = ["#d9534f" if g == "GPC3-high" else "#4f81bd" for g in df["gpc3_group"]]
    ax.bar(df["case_submitter_id"], df["tpm_unstranded"], color=colors)
    ax.set_ylabel("GPC3 expression (TPM)")
    ax.set_xlabel("TCGA-LIHC case")
    ax.set_title("TCGA-LIHC 10-case GPC3 expression distribution")
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    bar_path = ASSETS / "tcga10_gpc3_tpm_bar.png"
    fig.savefig(bar_path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
    ax.scatter(df["svs_size_mb_actual"], df["tpm_unstranded"], s=80, c=colors, edgecolor="#333")
    for _, row in df.iterrows():
        ax.text(row["svs_size_mb_actual"], row["tpm_unstranded"], row["case_submitter_id"].split("-")[-1], fontsize=8)
    ax.set_xlabel("SVS file size (MB)")
    ax.set_ylabel("GPC3 expression (TPM)")
    ax.set_title("Pilot data check: slide size vs GPC3 expression")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    scatter_path = ASSETS / "tcga10_size_vs_gpc3.png"
    fig.savefig(scatter_path)
    plt.close(fig)
    return bar_path, scatter_path


def write_summary_files(df):
    ASSETS.mkdir(parents=True, exist_ok=True)
    out_csv = DL / "tcga_lihc_10_gpc3_summary.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    summary = {
        "n_cases": int(len(df)),
        "gpc3_tpm_min": float(df["tpm_unstranded"].min()),
        "gpc3_tpm_median": float(df["tpm_unstranded"].median()),
        "gpc3_tpm_max": float(df["tpm_unstranded"].max()),
        "gpc3_high_cases": int((df["gpc3_group"] == "GPC3-high").sum()),
        "gpc3_low_cases": int((df["gpc3_group"] == "GPC3-low").sum()),
        "total_svs_size_gb": float(df["svs_size_mb_actual"].sum() / 1024),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (DL / "tcga_lihc_10_gpc3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_csv, summary


def xml_escape(s):
    return escape(str(s), quote=False)


def tx(shape_id, x, y, w, h, text, size=20, color="111111", bold=False, align="l"):
    bold_attr = 'b="1"' if bold else ""
    paras = []
    for raw in str(text).split("\n"):
        raw = raw.strip()
        if not raw:
            paras.append("<a:p/>")
            continue
        paras.append(
            f'<a:p><a:pPr algn="{align}"/><a:r><a:rPr lang="ko-KR" sz="{size*100}" {bold_attr}>'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:rPr><a:t>{xml_escape(raw)}</a:t></a:r></a:p>'
        )
    return f"""
    <p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Text"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>
    <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>
    <p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0"/><a:lstStyle/>{''.join(paras)}</p:txBody></p:sp>
    """


def rect(shape_id, x, y, w, h, fill="FFFFFF", line="D9D9D9"):
    return f"""
    <p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Rect"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
    <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
    <a:solidFill><a:srgbClr val="{fill}"/></a:solidFill><a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln></p:spPr>
    <p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody></p:sp>
    """


def line(shape_id, x1, y1, x2, y2, stroke="D9E2F3", width=12000):
    return f"""
    <p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{shape_id}" name="Line"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>
    <p:spPr><a:xfrm><a:off x="{x1}" y="{y1}"/><a:ext cx="{x2-x1}" cy="{y2-y1}"/></a:xfrm><a:prstGeom prst="line"><a:avLst/></a:prstGeom>
    <a:ln w="{width}"><a:solidFill><a:srgbClr val="{stroke}"/></a:solidFill></a:ln></p:spPr><p:style/></p:cxnSp>
    """


def pic(shape_id, rel_id, x, y, w, h):
    return f"""
    <p:pic><p:nvPicPr><p:cNvPr id="{shape_id}" name="Picture"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
    <p:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
    <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>
    """


def slide_xml(slide_no, total, title, body="", subtitle="", image_rel=None, image_box=None, footer="TCGA-LIHC 10-case WSI/RNA pilot"):
    shapes = []
    sid = 2
    shapes.append(rect(sid, 0, 0, SLIDE_W, SLIDE_H, "FFFFFF", "FFFFFF")); sid += 1
    shapes.append(rect(sid, 0, 0, SLIDE_W, 125000, "2F5597", "2F5597")); sid += 1
    shapes.append(tx(sid, 520000, 270000, 10500000, 520000, title, 27, "111111", True)); sid += 1
    if subtitle:
        shapes.append(tx(sid, 530000, 820000, 10400000, 360000, subtitle, 15, "444444")); sid += 1
    shapes.append(line(sid, 520000, 1240000, 11300000, 1240000)); sid += 1
    if image_rel:
        x, y, w, h = image_box or (790000, 1500000, 10600000, 4100000)
        shapes.append(pic(sid, image_rel, x, y, w, h)); sid += 1
        if body:
            shapes.append(rect(sid, 790000, 5750000, 10600000, 440000, "FFF2CC", "E6B800")); sid += 1
            shapes.append(tx(sid, 1000000, 5840000, 10100000, 220000, body, 13, "111111", True)); sid += 1
    else:
        shapes.append(rect(sid, 760000, 1500000, 10600000, 4300000, "F7F9FC", "D9E2F3")); sid += 1
        shapes.append(tx(sid, 1080000, 1800000, 9900000, 3600000, body, 18, "111111")); sid += 1
    shapes.append(tx(sid, 10350000, 6350000, 950000, 220000, f"{slide_no}/{total}", 10, "666666", False, "r")); sid += 1
    shapes.append(tx(sid, 520000, 6350000, 6500000, 220000, footer, 10, "666666")); sid += 1
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>{''.join(shapes)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>"""


def rels(has_image=False, target=None):
    items = ['<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>']
    if has_image:
        items.append(f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>')
    return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(items) + '</Relationships>'


def simple_content_types(total):
    slide_overrides = "\n".join(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' for i in range(1, total+1))
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>
<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/><Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>{slide_overrides}<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/><Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/></Types>"""


def write_ppt(df, summary, bar_path, scatter_path):
    slides = [
        ("연구 결과 보강: TCGA-LIHC 10개 WSI + GPC3 RNA-seq", "기존 10x Xenium 단일 간암 슬라이드 분석에 TCGA-LIHC 10개 환자 단위 자료를 추가하였다.\n\n단, TCGA는 공간전사체가 아니라 bulk RNA-seq이므로, 10x의 격자별 공간 상관분석과 동일한 분석은 아니다.\n\n발표에서는 '공간분석 1개 + 환자 단위 WSI/RNA 보강 검증 10개'로 구분해 설명한다.", ""),
        ("왜 추가 데이터가 필요했나?", "기존 결과는 10x Genomics Xenium liver cancer 공개 예제 1개 슬라이드에서 얻은 결과였다.\n\n이 결과만으로 67~68% 예측 성능과 Grad-CAM/GPC3 불일치를 일반화하기에는 표본 수가 부족하다.\n\n그래서 TCGA-LIHC에서 H&E diagnostic slide SVS와 RNA-seq gene counts가 모두 있는 환자 10명을 추가로 확보했다.", ""),
        ("TCGA-LIHC 10개 데이터 필터링 과정", "1. GDC API에서 TCGA-LIHC 프로젝트 선택\n2. Diagnostic Slide / Slide Image / SVS 후보 379개 조회\n3. RNA-Seq / Gene Expression Quantification / augmented STAR gene counts 후보 424개 조회\n4. 같은 case ID가 존재하는 환자만 매칭\n5. 서버1 사양과 다운로드 시간을 고려해 SVS 20~600MB 범위에서 작은 파일 우선 10명 선택\n6. 총 다운로드 용량 약 2.0GB", ""),
        ("TCGA 10개 자료의 연구상 의미", "TCGA 10개는 Xenium처럼 위치별 GPC3 발현을 제공하지 않는다.\n\n따라서 Grad-CAM heatmap과 GPC3 발현지도의 공간 상관을 직접 계산할 수 없다.\n\n대신 환자/슬라이드 단위로 GPC3-high vs GPC3-low를 나누고, KimiaNet WSI 특징이 bulk GPC3 발현과 연결되는지 검증하는 확장 실험으로 사용한다.", ""),
        ("TCGA-LIHC 10명 GPC3 발현 분포", "TPM 기준 median 이상을 GPC3-high, 미만을 GPC3-low로 정의했다.", "bar"),
        ("파일 크기와 GPC3 발현 점검", "파일 크기는 분석 편의상 고른 기준이며, 생물학적 의미를 갖는 지표는 아니다.", "scatter"),
        ("기존 10x 결과와 TCGA 10개 보강의 차이", "10x Xenium 결과\n- 간암 슬라이드 1개\n- 위치별 GPC3 RNA 발현 가능\n- Grad-CAM x GPC3 공간 상관: r = -0.5836, p = 0.0087\n\nTCGA-LIHC 보강 결과\n- 환자 10명, SVS 10개, RNA TSV 10개\n- GPC3 bulk RNA TPM 확보\n- 공간 상관이 아니라 slide-level GPC3-high/low 검증 설계\n\n따라서 두 결과는 서로 보완적이다.", ""),
        ("컴퓨터 사양 때문에 왜 10개만 했는가?", "WSI SVS 파일은 한 장이 수십~수백 MB이고, 패치 추출과 KimiaNet feature extraction은 CPU/GPU/디스크 I/O를 크게 사용한다.\n\n현재 서버1 환경에서는 먼저 10개로 파이프라인을 검증하는 것이 안전하다.\n\n향후 SSD/GPU/배치 처리 환경이 안정되면 TCGA-LIHC 100개 이상으로 확장할 계획이다.", ""),
        ("향후 연구 계획: 100개 확장", "1. TCGA-LIHC 100개 SVS + RNA-seq 매칭\n2. GPC3 TPM 기준 high/low 또는 상위/하위 30% 분류\n3. 각 WSI에서 조직 patch 추출\n4. KimiaNet DenseNet-121 feature 추출\n5. slide-level pooling 또는 attention 기반 분류\n6. AUROC, accuracy, F1로 GPC3-high 예측 평가\n7. Grad-CAM/attention map으로 어떤 조직 영역이 예측에 기여했는지 시각화", ""),
        ("발표용 결론", "기존 10x 단일 슬라이드 분석은 공간적으로 정밀하지만 표본 수가 1개라는 한계가 있었다.\n\n이번에 TCGA-LIHC 10개 WSI+RNA-seq를 추가 확보하여 환자 단위 확장 검증의 기반을 만들었다.\n\n아직 TCGA 10개는 공간 상관분석이 아니라 slide-level 보강 검증 단계이며, 향후 100개 이상으로 확대해 GPC3-high 예측 성능을 검증할 예정이다.", ""),
    ]
    total = len(slides)
    img_targets = {"bar": "../media/tcga10_gpc3_tpm_bar.png", "scatter": "../media/tcga10_size_vs_gpc3.png"}
    with zipfile.ZipFile(OUT_PPT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", simple_content_types(total))
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/></Relationships>')
        ids = "".join(f'<p:sldId id="{255+i}" r:id="rId{i}"/>' for i in range(1, total+1))
        z.writestr("ppt/presentation.xml", f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId{total+1}"/></p:sldMasterIdLst><p:sldIdLst>{ids}</p:sldIdLst><p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="wide"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle/></p:presentation>')
        rel_items = "".join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>' for i in range(1,total+1))
        rel_items += f'<Relationship Id="rId{total+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        z.writestr("ppt/_rels/presentation.xml.rels", f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rel_items}</Relationships>')
        z.writestr("ppt/slideMasters/slideMaster1.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>')
        z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/></Relationships>')
        z.writestr("ppt/slideLayouts/slideLayout1.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1"><p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
        z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>')
        z.writestr("ppt/theme/theme1.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Office"><a:themeElements><a:clrScheme name="Office"><a:dk1><a:srgbClr val="000000"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="1F497D"/></a:dk2><a:lt2><a:srgbClr val="EEECE1"/></a:lt2><a:accent1><a:srgbClr val="4F81BD"/></a:accent1><a:accent2><a:srgbClr val="C0504D"/></a:accent2><a:accent3><a:srgbClr val="9BBB59"/></a:accent3><a:accent4><a:srgbClr val="8064A2"/></a:accent4><a:accent5><a:srgbClr val="4BACC6"/></a:accent5><a:accent6><a:srgbClr val="F79646"/></a:accent6><a:hlink><a:srgbClr val="0000FF"/></a:hlink><a:folHlink><a:srgbClr val="800080"/></a:folHlink></a:clrScheme><a:fontScheme name="Arial"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface="Malgun Gothic"/></a:majorFont><a:minorFont><a:latin typeface="Arial"/><a:ea typeface="Malgun Gothic"/></a:minorFont></a:fontScheme><a:fmtScheme name="Default"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements><a:objectDefaults/><a:extraClrSchemeLst/></a:theme>')
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        z.writestr("docProps/core.xml", f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>KimiaNet GPC3 HCC TCGA10 supplement</dc:title><dc:creator>Codex</dc:creator><cp:lastModifiedBy>Codex</cp:lastModifiedBy><dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified></cp:coreProperties>')
        z.writestr("docProps/app.xml", f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>Codex</Application><Slides>{total}</Slides><AppVersion>16.0000</AppVersion></Properties>')
        z.write(bar_path, "ppt/media/tcga10_gpc3_tpm_bar.png")
        z.write(scatter_path, "ppt/media/tcga10_size_vs_gpc3.png")
        for i, (title, body, image_key) in enumerate(slides, 1):
            has_image = image_key in img_targets
            z.writestr(f"ppt/slides/slide{i}.xml", slide_xml(i, total, title, body, image_rel="rId2" if has_image else None))
            z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", rels(has_image, img_targets.get(image_key)))


def write_site(df, summary, bar_path, scatter_path):
    SITE.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    if bar_path.resolve() != (ASSETS / bar_path.name).resolve():
        shutil.copy2(bar_path, ASSETS / bar_path.name)
    if scatter_path.resolve() != (ASSETS / scatter_path.name).resolve():
        shutil.copy2(scatter_path, ASSETS / scatter_path.name)
    rows_html = "\n".join(
        f"<tr><td>{r.case_submitter_id}</td><td>{r.gpc3_group}</td><td>{r.tpm_unstranded:.2f}</td><td>{r.svs_size_mb_actual:.1f} MB</td><td>{escape(r.svs_file_name)}</td></tr>"
        for r in df.itertuples()
    )
    html = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TCGA-LIHC GPC3 simulation</title>
<style>
body{{font-family:Arial,'Malgun Gothic',sans-serif;margin:0;background:#fff;color:#111}}
header{{border-top:8px solid #2f5597;padding:26px 42px;border-bottom:1px solid #ddd}}
h1{{margin:0;font-size:28px}} h2{{margin-top:34px;border-bottom:1px solid #ddd;padding-bottom:8px}}
main{{max-width:1180px;margin:0 auto;padding:28px 36px 60px}}
.note{{background:#fff2cc;border:1px solid #e6b800;padding:14px 16px;margin:18px 0}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}
.card{{border:1px solid #ddd;background:#f8f9fb;padding:16px}}
.value{{font-size:26px;font-weight:700;color:#2f5597}}
img{{max-width:100%;border:1px solid #ddd;background:#fff}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{border:1px solid #ddd;padding:8px;vertical-align:top}} th{{background:#f2f2f2}}
code{{background:#f2f2f2;padding:2px 4px}}
</style></head><body>
<header><h1>TCGA-LIHC 10개 WSI + GPC3 RNA-seq 보강 실습 사이트</h1>
<p>10x Xenium 단일 슬라이드 분석의 한계를 보완하기 위한 slide-level pilot dataset입니다.</p></header>
<main>
<div class="note"><b>중요:</b> TCGA는 공간전사체가 아니라 bulk RNA-seq입니다. 따라서 여기서는 Grad-CAM과 GPC3의 격자별 공간 상관이 아니라, WSI와 GPC3 bulk 발현의 slide-level 확장 검증을 준비합니다.</div>
<section class="grid">
<div class="card"><div>Cases</div><div class="value">{summary['n_cases']}</div></div>
<div class="card"><div>GPC3-high / low</div><div class="value">{summary['gpc3_high_cases']} / {summary['gpc3_low_cases']}</div></div>
<div class="card"><div>Median TPM</div><div class="value">{summary['gpc3_tpm_median']:.2f}</div></div>
<div class="card"><div>SVS total</div><div class="value">{summary['total_svs_size_gb']:.2f} GB</div></div>
</section>
<h2>GPC3 발현 분포</h2><img src="assets/tcga10_gpc3_tpm_bar.png" alt="GPC3 TPM bar">
<h2>파일 크기 점검</h2><img src="assets/tcga10_size_vs_gpc3.png" alt="size vs GPC3">
<h2>10개 매칭 데이터</h2><table><thead><tr><th>Case</th><th>Group</th><th>GPC3 TPM</th><th>SVS size</th><th>SVS file</th></tr></thead><tbody>{rows_html}</tbody></table>
<h2>실습 흐름</h2>
<ol>
<li>RNA TSV에서 <code>GPC3</code> TPM 값을 추출합니다.</li>
<li>median 기준으로 <code>GPC3-high</code>와 <code>GPC3-low</code>를 나눕니다.</li>
<li>SVS에서 tissue patch를 추출하고 KimiaNet 특징을 계산합니다.</li>
<li>slide-level feature pooling으로 GPC3-high/low 분류를 테스트합니다.</li>
<li>향후 100개 이상으로 확장해 AUROC, accuracy, F1을 평가합니다.</li>
</ol>
<h2>발표 문장</h2>
<p>기존 10x Xenium 분석은 간암 슬라이드 1개에 대한 공간 상관분석이었기 때문에 일반화에 한계가 있었다. 이를 보완하기 위해 TCGA-LIHC에서 H&E diagnostic slide와 GPC3 RNA-seq 발현값이 모두 있는 10명을 추가 확보했으며, 현재 서버 사양을 고려해 10개 pilot으로 시작했다. 후속 연구에서는 100개 이상으로 확장할 계획이다.</p>
</main></body></html>"""
    (SITE / "index.html").write_text(html, encoding="utf-8")


def main():
    df = load_tcga_summary()
    bar_path, scatter_path = make_plots(df)
    _, summary = write_summary_files(df)
    write_ppt(df, summary, bar_path, scatter_path)
    write_site(df, summary, bar_path, scatter_path)
    print(json.dumps({"ppt": str(OUT_PPT), "site": str(SITE), "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
