"""Assemble the two survey samples and compute normalised ISO coordinates.

The field mapping and sample selection adapt SJZU-Acoustics/soundscape-approp-place
(build/build_core.py, MIT). This study applies its own acoustic inclusion rules.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEPOSIT = DATA_DIR / "SSID_China_urban_soundscape_survey_2018_2025.xlsx"
CLEAN_DIR = ROOT / "work/01/outcome/clean_data"

MASTER_SIMPLE_MAP = {
    "STN": "交通噪声 ",
    "SHS": "人的声音",
    "SNS": "自然声 ",
    "SMN": "其他噪声 ",
    "PISO": "修正\nPISO",
    "EISO": "修正\nEISO",
    "pleasant": "PAQ01.愉快的\np",
    "chaotic": "PAQ02.混乱的\nch",
    "vibrant": "PAQ03.有活力的\nv",
    "uneventful": "PAQ04.平淡无事的\nu",
    "calm": "PAQ05.平静的\nca",
    "annoying": "PAQ06.恼人的\na",
    "eventful": "PAQ07.多事件的\ne",
    "monotonous": "PAQ08.单调的\nm",
    "OA": "声环境综合评价",
    "SA": "声环境协调度",
    "Lo": "吵闹程度",
    "DFV": "到访频率",
    "VW": "希望频率",
    "WHO总分": "WHO情绪自评价总分",
    "WHO总分分组": "幸福感分组",
    "WHO01": "WHO01.我感到很高兴愉快，精神饱满。",
    "WHO02": "WHO0.我感到平静放松。",
    "WHO03": "WHO03.我感到精力充沛。",
    "WHO04": "WHO04.我早上醒来感到神清气爽，焕然一新。\n（早上醒来神清气爽）",
    "WHO05": "WHO05.日常生活中充满了令我感兴趣的事情。\n（充满兴趣）",
    "Gender": "性别",
    "Age": "实际年龄",
    "Education": "受教育程度（修改3-大专在读     4-大学在读）",
    "Occupation": "职业情况",
    "结伴状况": "结伴状况",
    "是否为附近居民": "身份",
}


MASTER_ACOUSTIC_MAP = {
    f"{m}AZ": f"{m}-均值"
    for m in [
        "LAeq",
        "L5",
        "L10",
        "L50",
        "L90",
        "L95",
        "L5-L95",
        "L10-L90",
        "N",
        "N5",
        "N10",
        "N50",
        "N90",
        "N95",
        "N5/N95",
        "N10/N90",
        "S",
        "S5",
        "S95",
        "R",
        "R10",
        "R50",
        "F",
        "F10",
        "F50",
        "TC",
        "TA",
    ]
}


MASTER_SITE_LABEL = {
    "奥林匹克公园": "奥林匹克",
    "劳模园": "劳动公园",
    "罗氏圈生态公园": "罗士圈生态公园",
}


WHO_GROUP_MAP = {
    1: "LW",
    2: "HW",
}

EU_COUNTRY_FROM_CODE = {
    2: "United Kingdom",
    3: "Spain",
    4: "Italy",
    5: "Netherlands",
}

EU_COUNTRY_FROM_SITE = {
    "CamdenTown": "United Kingdom",
    "EustonTap": "United Kingdom",
    "MarchmontGarden": "United Kingdom",
    "PancrasLock": "United Kingdom",
    "RegentsParkFields": "United Kingdom",
    "RegentsParkJapan": "United Kingdom",
    "RussellSq": "United Kingdom",
    "StPaulsCross": "United Kingdom",
    "StPaulsRow": "United Kingdom",
    "TateModern": "United Kingdom",
    "TorringtonSq": "United Kingdom",
    "CarloV": "Spain",
    "CampoPrincipe": "Spain",
    "MiradorSanNicolas": "Spain",
    "PlazaBibRambla": "Spain",
    "MonumentoGaribaldi": "Italy",
    "SanMarco": "Italy",
    "Noorderplantsoen": "Netherlands",
}

CHINA_GENDER_MAP = {
    1: "Male",
    2: "Female",
}

CORE_VARIABLES = [
    {
        "clean_name": "traffic_noise",
        "original": "STN",
        "category": "sound_source_perception",
        "description": "Traffic noise rating",
    },
    {
        "clean_name": "human_sounds",
        "original": "SHS",
        "category": "sound_source_perception",
        "description": "Human sounds rating",
    },
    {
        "clean_name": "natural_sounds",
        "original": "SNS",
        "category": "sound_source_perception",
        "description": "Natural sounds rating",
    },
    {
        "clean_name": "other_noise",
        "original": "SMN",
        "category": "sound_source_perception",
        "description": "Other noise rating",
    },
    {
        "clean_name": "isop",
        "original": "PISO",
        "category": "iso_soundscape",
        "description": "ISOPleasant coordinate, SATP per-language adjusted angles, normalised to [-1, 1] (recomputed; raw workbook value kept as isop_src_raw)",
    },
    {
        "clean_name": "isoe",
        "original": "EISO",
        "category": "iso_soundscape",
        "description": "ISOEventful coordinate, SATP per-language adjusted angles, normalised to [-1, 1] (recomputed; raw workbook value kept as isoe_src_raw)",
    },
    {
        "clean_name": "pleasant",
        "original": "pleasant",
        "category": "affective_quality",
        "description": "Pleasant rating",
    },
    {
        "clean_name": "chaotic",
        "original": "chaotic",
        "category": "affective_quality",
        "description": "Chaotic rating",
    },
    {
        "clean_name": "vibrant",
        "original": "vibrant",
        "category": "affective_quality",
        "description": "Vibrant rating",
    },
    {
        "clean_name": "uneventful",
        "original": "uneventful",
        "category": "affective_quality",
        "description": "Uneventful rating",
    },
    {
        "clean_name": "calm",
        "original": "calm",
        "category": "affective_quality",
        "description": "Calm rating",
    },
    {
        "clean_name": "annoying",
        "original": "annoying",
        "category": "affective_quality",
        "description": "Annoying rating",
    },
    {
        "clean_name": "eventful",
        "original": "eventful",
        "category": "affective_quality",
        "description": "Eventful rating",
    },
    {
        "clean_name": "monotonous",
        "original": "monotonous",
        "category": "affective_quality",
        "description": "Monotonous rating",
    },
    {
        "clean_name": "overall_soundscape",
        "original": "OA",
        "category": "integrated_evaluation",
        "description": "Overall sound environment evaluation",
    },
    {
        "clean_name": "soundscape_appropriateness",
        "original": "SA",
        "category": "integrated_evaluation",
        "description": "Appropriateness of sound environment",
    },
    {
        "clean_name": "perceived_loudness",
        "original": "Lo",
        "category": "integrated_evaluation",
        "description": "Perceived loudness",
    },
    {
        "clean_name": "visit_frequency_current",
        "original": "DFV",
        "category": "visit_behaviour",
        "description": "Current visit frequency",
    },
    {
        "clean_name": "visit_frequency_desired",
        "original": "VW",
        "category": "visit_behaviour",
        "description": "Desired revisit frequency",
    },
    {
        "clean_name": "laeq_a",
        "original": "LAeqAZ",
        "category": "acoustic_average",
        "description": "A-weighted equivalent sound level, average channel",
    },
    {
        "clean_name": "l5_a",
        "original": "L5AZ",
        "category": "acoustic_average",
        "description": "A-weighted L5, average channel",
    },
    {
        "clean_name": "l10_a",
        "original": "L10AZ",
        "category": "acoustic_average",
        "description": "A-weighted L10, average channel",
    },
    {
        "clean_name": "l50_a",
        "original": "L50AZ",
        "category": "acoustic_average",
        "description": "A-weighted L50, average channel",
    },
    {
        "clean_name": "l90_a",
        "original": "L90AZ",
        "category": "acoustic_average",
        "description": "A-weighted L90, average channel",
    },
    {
        "clean_name": "l95_a",
        "original": "L95AZ",
        "category": "acoustic_average",
        "description": "A-weighted L95, average channel",
    },
    {
        "clean_name": "l5_l95_a",
        "original": "L5-L95AZ",
        "category": "acoustic_average",
        "description": "A-weighted L5-L95 spread, average channel",
    },
    {
        "clean_name": "l10_l90_a",
        "original": "L10-L90AZ",
        "category": "acoustic_average",
        "description": "A-weighted L10-L90 spread, average channel",
    },
    {
        "clean_name": "loudness_n",
        "original": "NAZ",
        "category": "psychoacoustic_average",
        "description": "Loudness, average channel",
    },
    {
        "clean_name": "loudness_n5",
        "original": "N5AZ",
        "category": "psychoacoustic_average",
        "description": "Loudness N5, average channel",
    },
    {
        "clean_name": "loudness_n10",
        "original": "N10AZ",
        "category": "psychoacoustic_average",
        "description": "Loudness N10, average channel",
    },
    {
        "clean_name": "loudness_n50",
        "original": "N50AZ",
        "category": "psychoacoustic_average",
        "description": "Loudness N50, average channel",
    },
    {
        "clean_name": "loudness_n90",
        "original": "N90AZ",
        "category": "psychoacoustic_average",
        "description": "Loudness N90, average channel",
    },
    {
        "clean_name": "loudness_n95",
        "original": "N95AZ",
        "category": "psychoacoustic_average",
        "description": "Loudness N95, average channel",
    },
    {
        "clean_name": "loudness_n5_n95",
        "original": "N5/N95AZ",
        "category": "psychoacoustic_average",
        "description": "Loudness N5/N95 ratio, average channel",
    },
    {
        "clean_name": "loudness_n10_n90",
        "original": "N10/N90AZ",
        "category": "psychoacoustic_average",
        "description": "Loudness N10/N90 ratio, average channel",
    },
    {
        "clean_name": "sharpness_s",
        "original": "SAZ",
        "category": "psychoacoustic_average",
        "description": "Sharpness, average channel",
    },
    {
        "clean_name": "sharpness_s5",
        "original": "S5AZ",
        "category": "psychoacoustic_average",
        "description": "Sharpness S5, average channel",
    },
    {
        "clean_name": "sharpness_s95",
        "original": "S95AZ",
        "category": "psychoacoustic_average",
        "description": "Sharpness S95, average channel",
    },
    {
        "clean_name": "roughness_r",
        "original": "RAZ",
        "category": "psychoacoustic_average",
        "description": "Roughness, average channel",
    },
    {
        "clean_name": "roughness_r10",
        "original": "R10AZ",
        "category": "psychoacoustic_average",
        "description": "Roughness R10, average channel",
    },
    {
        "clean_name": "roughness_r50",
        "original": "R50AZ",
        "category": "psychoacoustic_average",
        "description": "Roughness R50, average channel",
    },
    {
        "clean_name": "fluctuation_f",
        "original": "FAZ",
        "category": "psychoacoustic_average",
        "description": "Fluctuation strength, average channel",
    },
    {
        "clean_name": "fluctuation_f10",
        "original": "F10AZ",
        "category": "psychoacoustic_average",
        "description": "Fluctuation strength F10, average channel",
    },
    {
        "clean_name": "fluctuation_f50",
        "original": "F50AZ",
        "category": "psychoacoustic_average",
        "description": "Fluctuation strength F50, average channel",
    },
    {
        "clean_name": "tonality_tc",
        "original": "TCAZ",
        "category": "psychoacoustic_average",
        "description": "Tonality, Terhardt, average channel",
    },
]


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def optional_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column in df.columns:
        return to_numeric(df[column])
    return pd.Series(np.nan, index=df.index, dtype="float")


def clean_code(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    out = numeric.astype("Int64").astype("string")
    out = out.where(numeric.notna(), series.astype("string"))
    return out


def key_component(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .fillna("missing")
        .str.strip()
        .str.replace(r"\s+", "", regex=True)
        .str.replace("/", "-", regex=False)
    )


def make_site_key(prefix: str, site_code: pd.Series, site_label: pd.Series) -> pd.Series:
    return f"{prefix}_" + site_code.str.zfill(3) + "_" + key_component(site_label)


def map_who_group(series: pd.Series) -> pd.Series:
    codes = pd.to_numeric(series, errors="coerce").astype("Int64")
    return codes.map(WHO_GROUP_MAP).astype("string")


def who_low_flag(group: pd.Series) -> pd.Series:
    flag = pd.Series(np.nan, index=group.index, dtype="float")
    flag.loc[group.eq("LW").fillna(False)] = 1
    flag.loc[group.eq("HW").fillna(False)] = 0
    return flag


def normalise_china(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["row_id"] = [f"CN_{i:05d}" for i in range(1, len(df) + 1)]
    out["source_dataset"] = "China"
    out["source_sheet"] = df["source_sheet"]
    out["source_row_number"] = df["source_row_number"]
    out["respondent_original_id"] = clean_code(df["ID"])
    out["record_id"] = pd.NA
    out["session_id"] = pd.NA
    out["group_id"] = pd.NA
    out["location_id_raw"] = clean_code(df["LocationID"])
    out["site_code"] = clean_code(df["场地编码"])
    out["site_label"] = df["场地名称"].astype("string")
    out["site_key"] = make_site_key("CN", out["site_code"], out["site_label"])
    out["region_world"] = "China"
    out["country_code_raw"] = "1"
    out["country_name_from_code"] = "China"
    out["site_country_guess"] = "China"
    out["language_code_raw"] = clean_code(df["语言"])
    out["language_name"] = df["语言名称"].astype("string")
    out["survey_version"] = pd.NA
    out["start_time"] = pd.NaT
    out["end_time"] = pd.NaT
    out["latitude"] = pd.NA
    out["longitude"] = pd.NA
    out["who5_total"] = to_numeric(df["WHO总分"])
    out["who5_percent"] = out["who5_total"] / 25 * 100
    out["who5_group_code"] = to_numeric(df["WHO总分分组"]).astype("Int64")
    out["who5_group"] = map_who_group(df["WHO总分分组"])
    out["who5_low_flag"] = who_low_flag(out["who5_group"])
    for item in ["WHO01", "WHO02", "WHO03", "WHO04", "WHO05"]:
        out[item.lower()] = to_numeric(df[item])
    out["age"] = to_numeric(df["Age"])
    out["gender_raw"] = clean_code(df["Gender"])
    out["gender"] = to_numeric(df["Gender"]).map(CHINA_GENDER_MAP).astype("string")
    out["education_raw"] = clean_code(df["Education"])
    out["occupation_raw"] = clean_code(df["Occupation"])
    out["visitor_status_raw"] = clean_code(df["是否为附近居民"])
    out["companionship_raw"] = clean_code(df["结伴状况"])
    out["recording_length_s"] = optional_numeric(df, "RecordingLength")

    for spec in CORE_VARIABLES:
        out[spec["clean_name"]] = (
            to_numeric(df[spec["original"]]) if spec["original"] in df.columns else np.nan
        )

    apply_available_channel_rule(df, out)

    return out


# Column names for the two per-channel spread columns on the left ear.
LEFT_CHANNEL_QUIRKS = {"L5-L95": "L5L-95LZ", "L10-L90": "L10L-90LZ"}
# Spreads and ratios are derived from the coalesced percentiles: the master
# carries no complete two-ear mean for them. Recorded values cross-check only.
DERIVED_SPREADS = {"l5_l95_a": ("l5_a", "l95_a"), "l10_l90_a": ("l10_a", "l90_a")}
DERIVED_RATIOS = {
    "loudness_n5_n95": ("loudness_n5", "loudness_n95"),
    "loudness_n10_n90": ("loudness_n10", "loudness_n90"),
}


def apply_available_channel_rule(df: pd.DataFrame, out: pd.DataFrame) -> None:
    """Coalesce each acoustic metric as two-ear mean -> left -> right, gated by
    the master's 音频是否分析 flag, and carry channel provenance.

    """
    if "音频是否分析" not in df.columns:
        raise RuntimeError("音频是否分析 flag missing: missing survey data flag")
    audio_ok = to_numeric(df["音频是否分析"]).eq(1)
    laeq_l = to_numeric(df["LAeqLZ"])
    laeq_r = to_numeric(df["LAeqRZ"])
    out["audio_ok"] = audio_ok.astype(int)
    out["acoustic_channels"] = laeq_l.notna().astype(int) + laeq_r.notna().astype(int)
    out["binaural_ok"] = (laeq_l.notna() & laeq_r.notna()).astype(int)

    coalesced_spreads: dict[str, pd.Series] = {}
    for spec in CORE_VARIABLES:
        if "acoustic" not in spec["category"]:
            continue
        orig = spec["original"]
        if not orig.endswith("AZ"):
            raise RuntimeError(f"unexpected acoustic original name {orig}")
        base = orig[:-2]
        left = LEFT_CHANNEL_QUIRKS.get(base, f"{base}LZ")
        right = f"{base}RZ"
        for col in (orig, left, right):
            if col not in df.columns:
                raise RuntimeError(f"acoustic column {col} missing from the China frame")
        mean_vals = to_numeric(df[orig])
        lch = to_numeric(df[left])
        rch = to_numeric(df[right])
        both = lch.notna() & rch.notna()
        value = mean_vals.fillna(lch).fillna(rch).where(audio_ok)
        if spec["clean_name"] in DERIVED_SPREADS or spec["clean_name"] in DERIVED_RATIOS:
            coalesced_spreads[spec["clean_name"]] = value
            continue
        if (mean_vals.notna() & ~both).any():
            raise RuntimeError(f"{orig} present without both channels")
        if (mean_vals.isna() & both).any():
            raise RuntimeError(f"{orig} missing despite both channels")
        out[spec["clean_name"]] = value

    for spread, (hi, lo) in DERIVED_SPREADS.items():
        derived = out[hi] - out[lo]
        direct = coalesced_spreads[spread]
        check = derived.notna() & direct.notna()
        gap = (derived[check] - direct[check]).abs()
        if (gap > 0.011).any():
            raise RuntimeError(
                f"{spread}: derived spread disagrees with the recorded spread on "
                f"{int((gap > 0.011).sum())} rows (max gap {gap.max():.4f})"
            )
        out[spread] = derived
    for ratio, (hi, lo) in DERIVED_RATIOS.items():
        derived = out[hi] / out[lo]
        direct = coalesced_spreads[ratio]
        check = derived.notna() & direct.notna()
        gap = (derived[check] - direct[check]).abs()
        if (gap > 0.011).any():
            # A recorded two-ear ratio can be the mean of the per-channel
            # ratios rather than the ratio of the two-ear means; report, do not stop.
            print(
                f"note: {ratio}: derived ratio differs from the recorded value on "
                f"{int((gap > 0.011).sum())} rows (max gap {gap.max():.4f})"
            )
        out[ratio] = derived


def normalise_europe(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["row_id"] = [f"EU_{i:05d}" for i in range(1, len(df) + 1)]
    out["source_dataset"] = "Europe"
    out["source_sheet"] = df["source_sheet"]
    out["source_row_number"] = df["source_row_number"]
    out["respondent_original_id"] = clean_code(df["ID"])
    out["record_id"] = clean_code(df["RecordID"])
    out["session_id"] = df["SessionID"].astype("string")
    out["group_id"] = df["GroupID"].astype("string")
    out["location_id_raw"] = df["LocationID"].astype("string")
    out["site_code"] = clean_code(df["场地编码"])
    out["site_label"] = df["LocationID"].astype("string")
    out["site_key"] = make_site_key("EU", out["site_code"], out["site_label"])
    out["region_world"] = "Europe"
    out["country_code_raw"] = clean_code(df["所属国家"])
    country_code_numeric = pd.to_numeric(df["所属国家"], errors="coerce")
    out["country_name_from_code"] = country_code_numeric.map(EU_COUNTRY_FROM_CODE).astype("string")
    out["site_country_guess"] = df["LocationID"].map(EU_COUNTRY_FROM_SITE).astype("string")
    out["language_code_raw"] = clean_code(df["语言"])
    out["language_name"] = df["Language"].astype("string")
    out["survey_version"] = df["Survey_Version"].astype("string")
    out["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    out["end_time"] = pd.to_datetime(df["end_time"], errors="coerce")
    out["latitude"] = to_numeric(df["latitude"])
    out["longitude"] = to_numeric(df["longitude"])
    out["who5_total"] = to_numeric(df["WHO总分"])
    out["who5_percent"] = to_numeric(df["WHO总分百分制"])
    missing_percent = out["who5_percent"].isna() & out["who5_total"].notna()
    out.loc[missing_percent, "who5_percent"] = out.loc[missing_percent, "who5_total"] / 25 * 100
    out["who5_group_code"] = to_numeric(df["WHO总分分组"]).astype("Int64")
    out["who5_group"] = map_who_group(df["WHO总分分组"])
    out["who5_low_flag"] = who_low_flag(out["who5_group"])
    for item in ["WHO01", "WHO02", "WHO03", "WHO04", "WHO05"]:
        out[item.lower()] = to_numeric(df[item])
    out["age"] = to_numeric(df["Age"])
    out["gender_raw"] = df["Gender"].astype("string")
    out["gender"] = df["Gender"].astype("string")
    out["education_raw"] = df["Education"].astype("string")
    out["occupation_raw"] = df["Occupation"].astype("string")
    out["visitor_status_raw"] = df["misc03"].astype("string")
    out["companionship_raw"] = df["uni00"].astype("string")
    out["recording_length_s"] = optional_numeric(df, "RecordingLength")

    for spec in CORE_VARIABLES:
        out[spec["clean_name"]] = (
            to_numeric(df[spec["original"]]) if spec["original"] in df.columns else np.nan
        )

    # Noorderplantsoen contributes survey responses only (Supplementary Methods S1.1).
    park = out["location_id_raw"].eq("Noorderplantsoen")
    measured = park & out["laeq_a"].notna()
    if (
        park.sum() != 8
        or measured.sum() != 6
        or set(out.loc[measured, "group_id"]) != {"NP142", "NP144", "NP147", "NP151"}
    ):
        raise ValueError("Unexpected Groningen survey or recording identifiers")
    acoustic = [s["clean_name"] for s in CORE_VARIABLES if "acoustic" in s["category"]]
    out.loc[park, acoustic] = np.nan

    # The European release carries average-channel indicators only; provenance
    # columns mirror the China arm so downstream splits can treat both alike.
    has_acoustics = out["laeq_a"].notna()
    out["audio_ok"] = has_acoustics.astype(int)
    out["acoustic_channels"] = 2 * has_acoustics.astype(int)
    out["binaural_ok"] = has_acoustics.astype(int)

    return out


# --- SATP language-specific adjusted-angle ISO coordinates -------------------
# The eight perceived affective qualities form a circumplex, which ISO/TS
# 12913-3 projects onto ISOPleasant / ISOEventful axes. By default the eight
# descriptors are assumed equally spaced (0, 45, ... 315 deg). The Soundscape
# Attributes Translation Project (Aletta et al., 2024, Applied Acoustics 224:
# 110109, Table 4) showed that the empirical angles differ by language and
# provides "adjusted angles" for high-confidence translations. We compute the
# coordinates per survey language with these adjusted angles, using the
# normalised and centred projection of Aletta et al. as implemented in
# soundscapy (add_iso_coords, val_range (1, 5)): each response is centred on its
# own (max + min) / 2, projected, and normalised so the coordinates lie on a
# common [-1, 1] scale and are comparable across translations.
#
# The source workbook PISO/EISO already carried these adjusted angles (verified:
# regressing PISO/EISO on the eight items recovers Table 4 exactly, R2 = 1.0),
# but as un-normalised raw projection sums, so they were not comparable in
# absolute terms across languages. The raw values are retained as
# isop_src_raw / isoe_src_raw for provenance. Angle order matches
# PAQ_PROJECTION_ORDER.
PAQ_PROJECTION_ORDER = [
    "pleasant",
    "vibrant",
    "eventful",
    "chaotic",
    "annoying",
    "monotonous",
    "uneventful",
    "calm",
]
SATP_ADJUSTED_ANGLES = {
    "普通话": (0, 18, 38, 154, 171, 196, 217, 318),  # cmn (Mandarin), High confidence
    "eng": (0, 46, 94, 138, 177, 231, 275, 340),  # English, High confidence
    "spa": (0, 41, 103, 147, 174, 238, 279, 332),  # Spanish, High confidence
    "ita": (0, 57, 104, 142, 170, 274, 285, 336),  # Italian, High confidence
}
SATP_VAL_RANGE = (1, 5)


def _satp_iso_coords(values, angles_deg, val_range=SATP_VAL_RANGE):
    """Normalised, centred ISOPleasant/ISOEventful for one response.

    Replicates soundscapy.surveys.processing.add_iso_coords: each response is
    centred on its own (max + min) / 2, projected with cos/sin of the (adjusted)
    angles, and normalised by scale/2 * sum(|cos|) (resp. |sin|) so the result
    lies on [-1, 1]. Returns (nan, nan) if any descriptor is missing.
    """
    v = np.asarray(values, dtype=float)
    if np.any(np.isnan(v)):
        return np.nan, np.nan
    v = v - (v.max() + v.min()) / 2.0
    rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
    scale = max(val_range) - min(val_range)
    iso_pl = np.sum(np.cos(rad) * v) / (scale / 2.0 * np.sum(np.abs(np.cos(rad))))
    iso_ev = np.sum(np.sin(rad) * v) / (scale / 2.0 * np.sum(np.abs(np.sin(rad))))
    return float(iso_pl), float(iso_ev)


def apply_satp_normalised_coords(core: pd.DataFrame) -> pd.DataFrame:
    """Replace isop/isoe with SATP per-language normalised coordinates.

    The workbook PISO/EISO (already adjusted-angle but un-normalised) are kept
    as isop_src_raw / isoe_src_raw. isop/isoe are recomputed from the eight PAQ
    items with the language-specific adjusted angles in SATP_ADJUSTED_ANGLES.
    """
    core["isop_src_raw"] = core["isop"]
    core["isoe_src_raw"] = core["isoe"]

    def _row(row):
        angles = SATP_ADJUSTED_ANGLES.get(row["language_name"])
        if angles is None:
            return pd.Series({"isop": np.nan, "isoe": np.nan})
        pl, ev = _satp_iso_coords([row[c] for c in PAQ_PROJECTION_ORDER], angles)
        return pd.Series({"isop": pl, "isoe": ev})

    coords = core.apply(_row, axis=1)
    core["isop"] = coords["isop"].to_numpy()
    core["isoe"] = coords["isoe"].to_numpy()

    complete = core[PAQ_PROJECTION_ORDER].notna().all(axis=1)
    known = core["language_name"].isin(SATP_ADJUSTED_ANGLES)
    if int((complete & known & core["isop"].isna()).sum()) > 0:
        raise RuntimeError("SATP coordinate computation failed on complete-PAQ rows")
    unmapped = complete & ~known
    if int(unmapped.sum()) > 0:
        warnings.warn(
            f"{int(unmapped.sum())} rows have complete PAQs but an unmapped survey "
            f"language ({sorted(core.loc[unmapped, 'language_name'].dropna().unique())}); "
            "isop/isoe left as NaN",
            stacklevel=2,
        )
    return core


def build_core(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        core = pd.concat(
            [
                normalise_china(frames["China"]),
                normalise_europe(frames["Europe"]),
            ],
            ignore_index=True,
        )
    core["country_code_site_mismatch"] = (
        core["source_dataset"].eq("Europe")
        & core["country_name_from_code"].notna()
        & core["site_country_guess"].notna()
        & core["country_name_from_code"].ne(core["site_country_guess"])
    )
    core = apply_satp_normalised_coords(core)
    return core


def load_deposit_lut():
    from python_calamine import CalamineWorkbook

    rows = (
        CalamineWorkbook.from_path(str(DEPOSIT)).get_sheet_by_name("Survey_2018_2025").to_python()
    )
    hdr = [str(h) for h in rows[0]]
    mcol = {h: i for i, h in enumerate(hdr)}
    lut: dict[int, list] = {}
    for r in rows[1:]:
        try:
            rid = int(r[mcol["ID"]])
        except (TypeError, ValueError):
            continue
        if rid in lut:
            raise RuntimeError(f"duplicate ID {rid} in the survey workbook")
        lut[rid] = list(r) + [None] * (len(hdr) - len(r))
    return mcol, lut


def build_china_frame() -> pd.DataFrame:
    scaffold = pd.read_csv(
        DATA_DIR / "china_scaffold.csv", encoding="utf-8-sig", float_precision="round_trip"
    )
    mcol, lut = load_deposit_lut()
    ids = scaffold["ID"].astype(int)
    missing = [i for i in ids if i not in lut]
    if missing:
        raise RuntimeError(
            f"{len(missing)} sample IDs absent from the survey workbook: {missing[:5]}"
        )
    order = [lut[i] for i in ids]

    def master_series(name: str) -> pd.Series:
        j = mcol[name]
        vals = [r[j] for r in order]
        vals = [
            None if (v is None or (isinstance(v, str) and v.strip() == "")) else v for v in vals
        ]
        return pd.Series(vals, index=scaffold.index)

    df = pd.DataFrame(index=scaffold.index)
    df["source_dataset"] = "China"
    df["source_sheet"] = "中国数据"
    df["source_row_number"] = np.arange(2, len(scaffold) + 2)
    df["ID"] = ids
    df["语言"] = scaffold["语言"]
    df["语言名称"] = scaffold["语言名称"]

    for field, master_name in MASTER_SIMPLE_MAP.items():
        new = master_series(master_name)
        if field == "Age":
            # Free-text ages ("60+", "30-40", ...) keep their digitised value
            # from the scaffold; every numeric age comes from the workbook.
            text = pd.to_numeric(new, errors="coerce").isna() & new.notna()
            new = new.where(~text, scaffold["age_digitised"])
        df[field] = new

    # Retain the response and code the invalid age as missing.
    df.loc[ids.eq(1204).to_numpy(), "Age"] = None

    df["音频是否分析"] = pd.to_numeric(master_series("音频是否分析"), errors="coerce")
    columns = {}
    for code, name in MASTER_ACOUSTIC_MAP.items():
        key = code[:-2]
        columns[code] = master_series(name)
        columns[LEFT_CHANNEL_QUIRKS.get(key, key + "LZ")] = master_series(key + "-L")
        columns[key + "RZ"] = master_series(key + "-R")
    df = pd.concat([df, pd.DataFrame(columns)], axis=1)

    site = master_series("地点").astype("string").str.strip()
    site = site.replace(MASTER_SITE_LABEL)
    df["场地名称"] = site
    df["LocationID"] = site
    df["场地编码"] = pd.to_numeric(master_series("场地编码"), errors="coerce").astype(int)

    return df


def build_europe_frame() -> pd.DataFrame:
    df = pd.read_csv(
        DATA_DIR / "europe_rows.csv",
        encoding="utf-8-sig",
        low_memory=False,
        float_precision="round_trip",
    )
    df.insert(0, "source_dataset", "Europe")
    df.insert(1, "source_sheet", "欧洲数据")
    df.insert(2, "source_row_number", np.arange(2, len(df) + 2))
    return df


def main():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    core = build_core({"China": build_china_frame(), "Europe": build_europe_frame()})
    sample = core[core["who5_group"].notna()].copy()
    if len(sample) != 3950 or sample.site_key.nunique() != 30:
        raise ValueError("Unexpected sample size or site count.")
    if not (sample.who5_total.lt(13) == sample.who5_group.eq("LW")).all():
        raise ValueError("WHO-5 group does not match the raw score.")
    sample.to_csv(CLEAN_DIR / "clean_core_who_complete.csv", index=False, encoding="utf-8-sig")
    print(f"Prepared {len(sample):,} responses at {sample.site_key.nunique()} sites.")


if __name__ == "__main__":
    main()
