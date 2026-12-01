"""Deterministic 1-hop and 2-hop medical knowledge probes for mechanistic looping & Plato testing.

- 1-hop probes: direct clinical factual recall (drug class, indication, organ, biomarker, abbreviation, hallmark presentation)
- 2-hop probes: chained clinical reasoning (presentation -> underlying condition -> first-line treatment / test / mechanism),
  specifically designed to test whether recurrent loop depth helps multi-step medical retrieval.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class MedicalProbe:
    probe_id: str
    relation: str
    subject: str
    prompt: str
    answer: str
    aliases: tuple[str, ...] = ()
    hops: int = 1


DRUG_CLASS_FACTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("metformin", "biguanide", ("biguanides",)),
    ("lisinopril", "ACE", ("angiotensin",)),
    ("enalapril", "ACE", ("angiotensin",)),
    ("ramipril", "ACE", ("angiotensin",)),
    ("losartan", "ARB", ("angiotensin",)),
    ("valsartan", "ARB", ("angiotensin",)),
    ("atorvastatin", "statin", ("HMG",)),
    ("rosuvastatin", "statin", ("HMG",)),
    ("simvastatin", "statin", ("HMG",)),
    ("omeprazole", "proton", ("PPI",)),
    ("pantoprazole", "proton", ("PPI",)),
    ("famotidine", "H2", ("histamine",)),
    ("metoprolol", "beta", ("beta-blocker",)),
    ("propranolol", "beta", ("beta-blocker",)),
    ("carvedilol", "beta", ("beta-blocker",)),
    ("amlodipine", "calcium", ("CCB",)),
    ("diltiazem", "calcium", ("CCB",)),
    ("verapamil", "calcium", ("CCB",)),
    ("furosemide", "loop", ("diuretic",)),
    ("bumetanide", "loop", ("diuretic",)),
    ("hydrochlorothiazide", "thiazide", ("diuretic",)),
    ("spironolactone", "potassium", ("aldosterone", "diuretic")),
    ("amoxicillin", "penicillin", ("beta-lactam", "antibiotic")),
    ("azithromycin", "macrolide", ("antibiotic",)),
    ("ciprofloxacin", "fluoroquinolone", ("quinolone",)),
    ("levofloxacin", "fluoroquinolone", ("quinolone",)),
    ("doxycycline", "tetracycline", ("antibiotic",)),
    ("ceftriaxone", "cephalosporin", ("beta-lactam",)),
    ("vancomycin", "glycopeptide", ("antibiotic",)),
    ("sertraline", "SSRI", ("selective",)),
    ("fluoxetine", "SSRI", ("selective",)),
    ("venlafaxine", "SNRI", ("serotonin",)),
    ("lorazepam", "benzodiazepine", ("benzo",)),
    ("diazepam", "benzodiazepine", ("benzo",)),
    ("ibuprofen", "NSAID", ("nonsteroidal",)),
    ("naproxen", "NSAID", ("nonsteroidal",)),
    ("morphine", "opioid", ("narcotic",)),
    ("fentanyl", "opioid", ("narcotic",)),
    ("prednisone", "corticosteroid", ("steroid", "glucocorticoid")),
    ("dexamethasone", "corticosteroid", ("steroid", "glucocorticoid")),
    ("apixaban", "anticoagulant", ("DOAC", "factor")),
    ("warfarin", "anticoagulant", ("vitamin",)),
    ("clopidogrel", "antiplatelet", ("P2Y12",)),
    ("empagliflozin", "SGLT2", ("sodium",)),
    ("semaglutide", "GLP-1", ("incretin",)),
    ("sitagliptin", "DPP-4", ("gliptin",)),
    ("glipizide", "sulfonylurea", ()),
    ("albuterol", "beta-2", ("bronchodilator", "SABA")),
    ("ondansetron", "5-HT3", ("serotonin", "antiemetic")),
    ("fluconazole", "antifungal", ("azole", "triazole")),
    ("acyclovir", "antiviral", ("nucleoside",)),
    ("haloperidol", "antipsychotic", ("typical", "first-generation")),
    ("quetiapine", "antipsychotic", ("atypical", "second-generation")),
    ("levetiracetam", "anticonvulsant", ("antiepileptic",)),
]

DRUG_INDICATION_FACTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("metformin", "diabetes", ("hyperglycemia", "type")),
    ("levothyroxine", "hypothyroidism", ("thyroid",)),
    ("methimazole", "hyperthyroidism", ("Graves",)),
    ("allopurinol", "gout", ("hyperuricemia",)),
    ("colchicine", "gout", ()),
    ("albuterol", "asthma", ("bronchospasm", "COPD")),
    ("sumatriptan", "migraine", ("migraines", "headache")),
    ("nitroglycerin", "angina", ("chest",)),
    ("amiodarone", "arrhythmia", ("arrhythmias", "atrial", "ventricular")),
    ("atorvastatin", "hyperlipidemia", ("hypercholesterolemia", "cholesterol")),
    ("lisinopril", "hypertension", ("high", "heart")),
    ("omeprazole", "GERD", ("gastroesophageal", "acid", "ulcer")),
    ("ondansetron", "nausea", ("vomiting",)),
    ("tamsulosin", "benign", ("BPH", "prostatic")),
    ("alendronate", "osteoporosis", ()),
    ("methotrexate", "rheumatoid", ("psoriasis", "cancer")),
    ("hydroxychloroquine", "lupus", ("malaria", "rheumatoid")),
    ("oseltamivir", "influenza", ("flu",)),
    ("isoniazid", "tuberculosis", ("TB",)),
    ("naloxone", "opioid", ("overdose",)),
    ("flumazenil", "benzodiazepine", ("overdose",)),
    ("N-acetylcysteine", "acetaminophen", ("paracetamol",)),
    ("epinephrine", "anaphylaxis", ("cardiac",)),
    ("donepezil", "Alzheimer", ("dementia",)),
    ("carbidopa-levodopa", "Parkinson", ()),
    ("lithium", "bipolar", ("mania",)),
    ("latanoprost", "glaucoma", ("ocular",)),
    ("isotretinoin", "acne", ()),
    ("filgrastim", "neutropenia", ()),
]

CONDITION_ORGAN_FACTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("cirrhosis", "liver", ("hepatic",)),
    ("hepatitis", "liver", ("hepatic",)),
    ("pneumonia", "lungs", ("lung", "pulmonary")),
    ("emphysema", "lungs", ("lung", "pulmonary")),
    ("nephritis", "kidneys", ("kidney", "renal")),
    ("glomerulonephritis", "kidneys", ("kidney", "renal")),
    ("cystitis", "bladder", ("urinary",)),
    ("myocarditis", "heart", ("cardiac", "myocardium")),
    ("pericarditis", "heart", ("pericardium",)),
    ("endocarditis", "heart", ("cardiac",)),
    ("gastritis", "stomach", ("gastric",)),
    ("diverticulitis", "colon", ("large", "intestine")),
    ("appendicitis", "appendix", ()),
    ("pancreatitis", "pancreas", ()),
    ("cholecystitis", "gallbladder", ()),
    ("splenomegaly", "spleen", ()),
    ("thyroiditis", "thyroid", ()),
    ("meningitis", "brain", ("meninges", "central")),
    ("glioblastoma", "brain", ()),
    ("glaucoma", "eye", ("eyes", "optic")),
    ("cataract", "eye", ("eyes", "lens")),
    ("otitis media", "ear", ("middle", "ears")),
    ("osteomyelitis", "bone", ("bones",)),
    ("prostatitis", "prostate", ()),
    ("endometriosis", "uterus", ("pelvis", "endometrium")),
    ("leukemia", "blood", ("bone",)),
]

BIOMARKER_FACTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("troponin", "myocardial", ("heart", "cardiac")),
    ("BNP", "heart", ("cardiac",)),
    ("D-dimer", "thrombosis", ("pulmonary", "clot", "venous")),
    ("HbA1c", "diabetes", ("glucose", "glycemic")),
    ("TSH", "thyroid", ()),
    ("creatinine", "kidney", ("renal", "kidneys")),
    ("lipase", "pancreatitis", ("pancreas",)),
    ("PSA", "prostate", ()),
    ("CA-125", "ovarian", ()),
    ("CEA", "colorectal", ("colon",)),
    ("AFP", "liver", ("hepatocellular", "testicular")),
    ("ferritin", "iron", ("anemia",)),
    ("procalcitonin", "bacterial", ("sepsis",)),
    ("ANA", "lupus", ("autoimmune",)),
    ("uric acid", "gout", ()),
    ("ammonia", "hepatic", ("liver",)),
    ("INR", "coagulation", ("clotting", "warfarin")),
    ("cortisol", "adrenal", ("Cushing",)),
    ("calcitonin", "medullary", ("thyroid",)),
]

ABBREVIATION_FACTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("SOB", "shortness", ()),
    ("HTN", "hypertension", ()),
    ("CAD", "coronary", ()),
    ("CHF", "congestive", ("chronic",)),
    ("COPD", "chronic", ()),
    ("CKD", "chronic", ()),
    ("AKI", "acute", ()),
    ("UTI", "urinary", ()),
    ("GERD", "gastroesophageal", ()),
    ("DVT", "deep", ()),
    ("PE", "pulmonary", ()),
    ("MI", "myocardial", ()),
    ("CVA", "cerebrovascular", ()),
    ("TIA", "transient", ()),
    ("AFib", "atrial", ()),
    ("BPH", "benign", ()),
    ("SLE", "systemic", ()),
    ("IBD", "inflammatory", ()),
    ("OSA", "obstructive", ()),
    ("EKG", "electrocardiogram", ()),
]

SYMPTOM_CONDITION_FACTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("exertional substernal chest pain relieved by rest", "angina", ("coronary",)),
    ("polyuria, polydipsia, and polyphagia", "diabetes", ()),
    ("right lower quadrant pain at McBurney point", "appendicitis", ()),
    ("right upper quadrant pain with positive Murphy sign", "cholecystitis", ()),
    ("epigastric pain radiating to the back with elevated lipase", "pancreatitis", ()),
    ("sudden thunderclap headache", "subarachnoid", ("hemorrhage",)),
    ("unilateral throbbing headache with photophobia and aura", "migraine", ()),
    ("painful vesicular rash in a unilateral dermatome", "shingles", ("herpes",)),
    ("bulls-eye target rash after a tick bite", "Lyme", ()),
    ("butterfly malar rash across the cheeks and nose", "lupus", ("SLE",)),
    ("acute monoarticular pain in the first metatarsophalangeal joint", "gout", ()),
    ("resting pill-rolling tremor, bradykinesia, and cogwheel rigidity", "Parkinson", ()),
    ("fever, nuchal rigidity, and photophobia", "meningitis", ()),
    ("hoarseness, cold intolerance, weight gain, and fatigue", "hypothyroidism", ()),
    ("heat intolerance, weight loss, tremor, and exophthalmos", "hyperthyroidism", ("Graves",)),
    ("orthopnea, paroxysmal nocturnal dyspnea, and bilateral pedal edema", "heart", ("CHF",)),
    ("morning joint stiffness lasting over one hour in symmetric small joints", "rheumatoid", ()),
    ("proximal muscle weakness and heliotrope rash over the eyelids", "dermatomyositis", ()),
    ("jaw claudication, temporal headache, and vision loss in an older adult", "giant", ("temporal",)),
]

# 2-hop clinical reasoning probes: presentation/clue -> latent diagnosis -> drug/test/organ/antidote
TWO_HOP_CLINICAL_FACTS: list[tuple[str, str, str, tuple[str, ...]]] = [
    (
        "bulls-eye target rash after a tick bite",
        "A patient develops a bulls-eye target rash after a tick bite; the first-line oral antibiotic is",
        "doxycycline",
        ("amoxicillin",),
    ),
    (
        "right upper quadrant pain with positive Murphy sign",
        "A patient presents with right upper quadrant pain and positive Murphy sign; the initial imaging test of choice is",
        "ultrasound",
        ("ultrasonography", "abdominal"),
    ),
    (
        "sudden thunderclap headache",
        "A patient arrives with a sudden severe thunderclap headache; the immediate first-line imaging study is a non-contrast head",
        "CT",
        ("computed",),
    ),
    (
        "pinpoint pupils and respiratory depression",
        "An unresponsive patient has pinpoint pupils and severe respiratory depression; the immediate reversal agent to administer is",
        "naloxone",
        ("Narcan",),
    ),
    (
        "acute urticaria, wheezing, and hypotension after a bee sting",
        "A patient develops urticaria, wheezing, and hypotension minutes after a bee sting; the immediate life-saving medication is intramuscular",
        "epinephrine",
        ("adrenaline",),
    ),
    (
        "resting pill-rolling tremor and cogwheel rigidity",
        "A patient has resting pill-rolling tremor, bradykinesia, and cogwheel rigidity; the primary neurotransmitter depleted in the substantia nigra is",
        "dopamine",
        ("dopaminergic",),
    ),
    (
        "jaw claudication, temporal headache, and vision loss",
        "An older adult has jaw claudication, temporal headache, and acute vision loss; immediate high-dose therapy should be started with",
        "corticosteroids",
        ("prednisone", "steroids", "methylprednisolone", "glucocorticoids"),
    ),
    (
        "severe acetaminophen overdose",
        "A patient ingested a toxic overdose of acetaminophen 6 hours ago; the specific antidote to prevent hepatic necrosis is",
        "N-acetylcysteine",
        ("acetylcysteine", "NAC"),
    ),
    (
        "fever, nuchal rigidity, and photophobia",
        "A young adult presents with fever, nuchal rigidity, and photophobia; the definitive diagnostic procedure (if no signs of increased ICP) is a",
        "lumbar",
        ("spinal", "LP"),
    ),
    (
        "butterfly malar rash and anti-dsDNA antibodies",
        "A young woman has a butterfly malar rash, arthralgias, and positive ANA; the cornerstone immunomodulatory drug given to almost all patients is",
        "hydroxychloroquine",
        ("Plaquenil",),
    ),
    (
        "acute monoarticular first MTP joint swelling with negatively birefringent crystals",
        "A patient has acute first metatarsophalangeal joint arthritis with needle-shaped negatively birefringent crystals; the metabolic compound deposited is",
        "uric",
        ("urate", "monosodium"),
    ),
    (
        "hoarseness, cold intolerance, and elevated TSH",
        "A patient has cold intolerance, weight gain, fatigue, and markedly elevated TSH; the standard hormone replacement medication is",
        "levothyroxine",
        ("thyroxine", "Synthroid"),
    ),
    (
        "polyuria, polydipsia, ketonuria, and Kussmaul respirations",
        "A patient with type 1 diabetes has polyuria, fruity breath, metabolic acidosis, and Kussmaul respirations; after IV fluids, the essential hormone infusion is",
        "insulin",
        ("regular",),
    ),
    (
        "painful vesicular rash in a unilateral thoracic dermatome",
        "An older adult develops a painful vesicular rash confined to a single unilateral thoracic dermatome; the reactivated virus belongs to the family",
        "herpes",
        ("varicella", "VZV", "herpesvirus"),
    ),
    (
        "chronic watery diarrhea triggered by wheat and barley",
        "A patient has chronic diarrhea, iron deficiency anemia, and weight loss triggered by gluten; the primary serologic screening antibody targets tissue",
        "transglutaminase",
        ("tTG",),
    ),
    (
        "flank pain radiating to the groin with hematuria",
        "A patient presents with severe colicky flank pain radiating to the groin and microscopic hematuria; the most sensitive imaging modality is non-contrast",
        "CT",
        ("computed", "ultrasound"),
    ),
    (
        "pulseless ventricular tachycardia",
        "A hospitalized patient becomes unresponsive and the monitor shows ventricular fibrillation; the immediate priority intervention alongside CPR is",
        "defibrillation",
        ("shock", "unsynchronized"),
    ),
    (
        "warfarin toxicity with INR of 9 and active bleeding",
        "A patient on warfarin has an INR of 9.5 with active gastrointestinal bleeding; alongside prothrombin complex concentrate, the reversal vitamin is",
        "vitamin",
        ("K", "phytonadione"),
    ),
    (
        "unfractionated heparin overdose with bleeding",
        "A patient receiving unfractionated heparin develops severe bleeding; the specific intravenous reversal agent is",
        "protamine",
        (),
    ),
    (
        "classic watery diarrhea after broad-spectrum antibiotics",
        "A hospitalized patient develops severe watery diarrhea after clindamycin therapy; the causative anaerobic spore-forming bacterium is",
        "Clostridioides",
        ("Clostridium", "C."),
    ),
    (
        "persistent dry cough after starting lisinopril",
        "A hypertensive patient develops a persistent dry cough two weeks after starting lisinopril; the vasoactive peptide accumulating in the airways is",
        "bradykinin",
        (),
    ),
    (
        "morning stiffness over 1 hour in symmetric MCP and PIP joints",
        "A patient has symmetric MCP and PIP joint swelling with prolonged morning stiffness; the first-line disease-modifying antirheumatic drug is",
        "methotrexate",
        ("MTX",),
    ),
    (
        "unilateral calf swelling, warmth, and positive compression ultrasound",
        "A postoperative patient has unilateral calf swelling and a confirmed proximal deep vein thrombosis; the immediate therapeutic class required is",
        "anticoagulation",
        ("anticoagulant", "heparin", "apixaban", "rivaroxaban"),
    ),
    (
        "painless hematuria in a long-term smoker",
        "A 68-year-old smoker presents with painless gross hematuria; the primary malignancy that must be ruled out by cystoscopy arises in the",
        "bladder",
        ("urothelial", "transitional"),
    ),
    (
        "Kayser-Fleischer rings and low ceruloplasmin",
        "A young adult has liver disease, neuropsychiatric symptoms, and corneal Kayser-Fleischer rings; the trace metal abnormally accumulating in tissues is",
        "copper",
        (),
    ),
    (
        "bronze skin, diabetes, and elevated transferrin saturation",
        "A middle-aged man has cirrhosis, diabetes, and hyperpigmented skin with elevated ferritin; the element overloaded in his organs is",
        "iron",
        (),
    ),
    (
        "severe hypertension, episodic headache, diaphoresis, and palpitations",
        "A patient has paroxysmal severe hypertension, palpitations, and diaphoresis; the neuroendocrine tumor most commonly arises in the",
        "adrenal",
        ("medulla", "pheochromocytoma"),
    ),
    (
        "fatigable ptosis and diplopia worse at the end of the day",
        "A patient has fluctuating ptosis and diplopia that worsen with sustained upward gaze; autoantibodies target postsynaptic receptors for",
        "acetylcholine",
        ("ACh", "nicotinic"),
    ),
    (
        "elevated opening pressure, fever, and gram-positive lancet-shaped diplococci",
        "A patient with acute bacterial meningitis has CSF Gram stain showing gram-positive lancet-shaped diplococci; the pathogen is Streptococcus",
        "pneumoniae",
        ("pneumococcus",),
    ),
    (
        "hyperkalemia with peaked T waves and widened QRS",
        "A patient with renal failure has serum potassium 7.4 mEq/L and widened QRS complexes on ECG; the immediate agent to stabilize the cardiac membrane is intravenous",
        "calcium",
        (),
    ),
]

RELATION_TEMPLATES: dict[str, list[str]] = {
    "drug_class": [
        "In pharmacology, the medication {subject} belongs to the drug class of",
        "Clinically, {subject} is classified as a",
        "Medical reference: {subject} is a medication in the class of",
    ],
    "drug_indication": [
        "In clinical practice, {subject} is primarily prescribed to treat",
        "The primary medical indication for {subject} is",
        "Physicians commonly prescribe {subject} for the management of",
    ],
    "condition_organ": [
        "In medicine, the condition {subject} primarily affects the",
        "The primary organ or anatomical structure involved in {subject} is the",
        "Clinically, {subject} is a disorder of the",
    ],
    "biomarker_condition": [
        "In laboratory medicine, an abnormal {subject} level is primarily used to evaluate",
        "Clinicians order a {subject} test primarily to assess",
        "The clinical biomarker {subject} is most closely associated with",
    ],
    "medical_abbreviation": [
        "In clinical documentation, the medical abbreviation {subject} stands for",
        "In a clinical chart, the abbreviation {subject} expands to",
        "Medical glossary: {subject} means",
    ],
    "symptom_condition": [
        "A patient presenting with {subject} most classically suggests",
        "In clinical diagnosis, {subject} is a hallmark presentation of",
    ],
}

RELATION_TABLES: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {
    "drug_class": DRUG_CLASS_FACTS,
    "drug_indication": DRUG_INDICATION_FACTS,
    "condition_organ": CONDITION_ORGAN_FACTS,
    "biomarker_condition": BIOMARKER_FACTS,
    "medical_abbreviation": ABBREVIATION_FACTS,
    "symptom_condition": SYMPTOM_CONDITION_FACTS,
}


def build_1hop_probes(
    relations: Sequence[str] | None = None,
    templates_per_fact: int = 2,
) -> list[MedicalProbe]:
    """Build deterministic 1-hop medical recall probes."""
    chosen = list(relations) if relations is not None else list(RELATION_TABLES.keys())
    probes: list[MedicalProbe] = []
    for rel in chosen:
        table = RELATION_TABLES[rel]
        templates = RELATION_TEMPLATES[rel][:templates_per_fact]
        for fact_idx, (subject, answer, aliases) in enumerate(table):
            for t_idx, tmpl in enumerate(templates):
                probes.append(
                    MedicalProbe(
                        probe_id=f"hop1_{rel}_{fact_idx:03d}_t{t_idx}",
                        relation=rel,
                        subject=subject,
                        prompt=tmpl.format(subject=subject),
                        answer=answer,
                        aliases=aliases,
                        hops=1,
                    )
                )
    return probes


def build_2hop_probes() -> list[MedicalProbe]:
    """Build deterministic 2-hop clinical reasoning probes."""
    return [
        MedicalProbe(
            probe_id=f"hop2_{idx:03d}",
            relation="two_hop_clinical",
            subject=subj,
            prompt=prompt,
            answer=ans,
            aliases=aliases,
            hops=2,
        )
        for idx, (subj, prompt, ans, aliases) in enumerate(TWO_HOP_CLINICAL_FACTS)
    ]


def split_probes_by_subject(
    probes: Sequence[MedicalProbe],
    cal_fraction: float = 0.65,
    seed: int = 42,
) -> tuple[list[MedicalProbe], list[MedicalProbe]]:
    """Split probes into calibration vs. test with strictly disjoint (relation, subject) keys."""
    rng = random.Random(seed)
    by_rel_subj: dict[tuple[str, str], list[MedicalProbe]] = {}
    for p in probes:
        by_rel_subj.setdefault((p.relation, p.subject), []).append(p)

    by_rel: dict[str, list[tuple[str, str]]] = {}
    for key in by_rel_subj:
        by_rel.setdefault(key[0], []).append(key)

    cal: list[MedicalProbe] = []
    test: list[MedicalProbe] = []
    for rel in sorted(by_rel.keys()):
        keys = sorted(by_rel[rel])
        rng.shuffle(keys)
        split_idx = max(1, int(len(keys) * cal_fraction))
        for k in keys[:split_idx]:
            cal.extend(by_rel_subj[k])
        for k in keys[split_idx:]:
            test.extend(by_rel_subj[k])
    return cal, test


def answer_matches_prediction(
    predicted_token_str: str,
    answer: str,
    aliases: Sequence[str] = (),
) -> bool:
    """Case-insensitive prefix match on the decoded first predicted token."""
    pred = predicted_token_str.strip().lower()
    if len(pred) < 1:
        return False
    targets = [answer.lower(), *(a.lower() for a in aliases)]
    for t in targets:
        if len(pred) == 1 and len(t) > 1:
            continue
        if t.startswith(pred) or pred.startswith(t):
            return True
    return False
