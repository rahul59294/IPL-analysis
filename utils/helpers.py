import re
import pandas as pd
from rapidfuzz import fuzz, process

# Canonical alias table mapping known name variations across IPL CSVs
# (2025 match files, historical ESPNCricinfo stats, order files, and auction CSV)
# to a single canonical lowercase identifier.
CANONICAL_ALIASES = {
    "lungisani ngidi": "l ngidi",
    "mohammad shami": "mohammed shami",
    "karn sharma": "kv sharma",
    "mohit sharma": "mm sharma",
    "mayank agarwal": "ma agarwal",
    "varun chakaravarthy": "cv varun",
    "varun chakravarthy": "cv varun",
    "wanindu hasaranga": "pw hasaranga",
    "nitish kumar reddy": "k nitish kumar reddy",
    "tt stubbs": "t stubbs",
    "tristan stubbs": "t stubbs",
    "nehal wadhera": "n wadhera",
    "vyshak vijaykumar": "v vyshak",
    "vijaykumar vyshak": "v vyshak",
    "dushmantha chameera": "pvd chameera",
    "rasikh dar": "rasikh salam",
    "uv patel": "um patel",
    "urvil patel": "um patel",
    "jamie overton": "j overton",
    "donovan ferreira": "d ferreira",
    "kamindu mendis": "phkd mendis",
    "spencer johnson": "sh johnson",
    "wiaan mulder": "pwa mulder",
    "william o rourke": "w orourke",
    "will orourke": "w orourke",
    "will o rourke": "w orourke",
    "tilak varma": "n tilak varma",
    "sai sudharsan": "b sai sudharsan",
    "prasidh krishna": "m prasidh krishna",
    "suryakumar yadav": "sa yadav",
    "s yadav": "sa yadav",
    "jasprit bumrah": "jj bumrah",
    "j bumrah": "jj bumrah",
    "virat kohli": "v kohli",
    "rohit sharma": "rg sharma",
    "ravindra jadeja": "ra jadeja",
    "r jadeja": "ra jadeja",
    "jos buttler": "jc buttler",
    "j buttler": "jc buttler",
    "kl rahul": "kl rahul",
    "k l rahul": "kl rahul",
    "faf du plessis": "f du plessis",
    "rishabh pant": "rr pant",
    "sanju samson": "sv samson",
    "ishaan kishan": "ishan kishan",
    "ishan kishan": "ishan kishan",
    "shreyas iyer": "ss iyer",
    "shubman gill": "shubman gill",
    "hardik pandya": "hh pandya",
    "krunal pandya": "kh pandya",
    "axar patel": "ar patel",
    "kuldeep yadav": "kuldeep yadav",
    "yuzvendra chahal": "ys chahal",
    "ravichandran ashwin": "r ashwin",
    "mohammed siraj": "mohammed siraj",
    "arshdeep singh": "arshdeep singh",
    "bhuvneshwar kumar": "b kumar",
    "t natarajan": "t natarajan",
    "pat cummins": "pj cummins",
    "mitchell starc": "ma starc",
    "josh hazlewood": "jr hazlewood",
    "trent boult": "ta boult",
    "kagiso rabada": "k rabada",
    "sunil narine": "sp narine",
    "andre russell": "ad russell",
    "glenn maxwell": "gj maxwell",
    "marcus stoinis": "mp stoinis",
    "nicholas pooran": "n pooran",
    "heinrich klaasen": "h klaasen",
    "quinton de kock": "q de kock",
    "david miller": "da miller",
    "liam livingstone": "ls livingstone",
    "phil salt": "pd salt",
    "philip salt": "pd salt",
    "jitesh sharma": "jm sharma",
    "nitish rana": "n rana",
    "venkatesh iyer": "vr iyer",
    "rinku singh": "rk singh",
    "rahul tewatia": "r tewatia",
    "rashid khan": "rashid khan",
    "noor ahmad": "noor ahmad",
    "matheesha pathirana": "m pathirana",
    "shivam dube": "s dube",
    "ruturaj gaikwad": "rd gaikwad",
    "yashasvi jaiswal": "ybk jaiswal",
    "riyan parag": "r parag",
    "dhruv jurel": "dc jurel",
    "shimron hetmyer": "so hetmyer",
    "abhishek sharma": "abhishek sharma",
    "travis head": "tm head",
    "aiden markram": "ak markram",
    "rajat patidar": "rm patidar",
    "devdutt padikkal": "d padikkal",
    "harshal patel": "hv patel",
    "deepak chahar": "dl chahar",
    "rahul chahar": "rd chahar",
    "khaleel ahmed": "kk ahmed",
    "avesh khan": "avesh khan",
    "mukesh kumar": "mukesh kumar",
    "harshit rana": "harshit rana",
    "vaibhav arora": "vg arora",
    "ramandeep singh": "ramandeep singh",
    "shashank singh": "shashank singh",
    "prabhsimran singh": "prabhsimran singh",
    "ashutosh sharma": "ashutosh sharma",
    "abhishek porel": "abishek porel",
    "abishek porel": "abishek porel",
    "sameer rizvi": "sameer rizvi",
    "angkrish raghuvanshi": "a raghuvanshi",
    "will jacks": "wg jacks",
    "tim david": "th david",
    "romario shepherd": "r shepherd",
    "mitchell marsh": "mr marsh",
    "jake fraser-mcgurk": "j fraser-mcgurk",
    "rovman powell": "r powell",
    "rahmanullah gurbaz": "rahmanullah gurbaz",
    "matthew short": "mw short",
    "devon conway": "dp conway",
    "rachin ravindra": "r ravindra",
    "sam curran": "sm curran",
    "marco jansen": "m jansen",
    "gerald coetzee": "g coetzee",
    "anrich nortje": "a nortje",
    "lockie ferguson": "lh ferguson",
    "tushar deshpande": "tu deshpande",
    "shardul thakur": "sn thakur",
    "umran malik": "umran malik",
    "akshar patel": "ar patel",
    "nandre burger": "n burger",
    "fazalhaq farooqi": "fazalhaq farooqi",
    "nuwan thushara": "n thushara",
    "maheesh theekshana": "m theekshana",
    "adam zampa": "a zampa",
    "mitchell santner": "mj santner",
    "glenn phillips": "gd phillips",
    "daryl mitchell": "dj mitchell",
    "moeen ali": "mm ali",
    "jonny bairstow": "jm bairstow",
    "kusal mendis": "kusal mendis",
    "azmatullah omarzai": "azmatullah omarzai",
    "jaydev unadkat": "jd unadkat",
    "ishant sharma": "i sharma",
    "umesh yadav": "ut yadav",
    "vijay shankar": "v shankar",
    "deepak hooda": "dj hooda",
    "shahrukh khan": "m shahrukh khan",
    "manish pandey": "mk pandey",
    "ajinkya rahane": "am rahane",
    "karun nair": "kk nair",
    "shai hope": "sd hope",
    "kyle mayers": "kr mayers",
    "jason holder": "jo holder",
    "alzarri joseph": "as joseph",
    "josh inglis": "jp inglis",
    "jacob bethell": "jg bethell",
    "dewald brevis": "d brevis",
    "sherfane rutherford": "se rutherford",
    "krunal pandya": "kh pandya",
    "suyash sharma": "suyash sharma",
    "yash dayal": "yash dayal",
    "mayank yadav": "mayank yadav",
    "mohsin khan": "mohsin khan",
    "ravi bishnoi": "ravi bishnoi",
    "ayush badoni": "a badoni",
    "abdul samad": "abdul samad",
    "shahbaz ahmed": "shahbaz ahmed",
    "washington sundar": "washington sundar",
    "akash deep": "akash deep",
    "mukesh choudhary": "mukesh choudhary",
    "simarjeet singh": "simarjeet singh",
    "chetan sakariya": "c sakariya",
    "sakib hussain": "sakib hussain",
    "vaibhav suryavanshi": "v suryavanshi",
    "ayush mhatre": "a mhatre",
    "anshukamboj": "a kamboj",
    "anshul kamboj": "a kamboj",
    "priyansh arya": "p arya",
    "naman dhir": "naman dhir",
    "robin minz": "r minz",
    "kumar kartikeya": "k kartikeya",
    "swapnil singh": "swapnil singh",
    "sandeep sharma": "sandeep sharma",
    "yudhvir singh": "yudhvir singh",
    "arjun tendulkar": "as tendulkar",
    "anuj rawat": "anuj rawat",
    "mahipal lomror": "mk lomror",
    "manav suthar": "m suthar",
    "darshan nalkande": "dg nalkande",
    "akash madhwal": "a madhwal",
    "abhinav manohar": "a manohar",
    "anukul roy": "as roy",
    "krishnappa gowtham": "k gowtham",
    "praveen dubey": "p dubey",
    "kulwant khejroliya": "k khejroliya",
    "luke wood": "lw wood",
    "reece topley": "rjw topley",
    "naveen-ul-haq": "naveen-ul-haq",
    "naveen ul haq": "naveen-ul-haq",
    "mandeep singh": "mandeep singh",
    "murugan ashwin": "m ashwin",
    "shreyas gopal": "s gopal",
    "kane williamson": "ks williamson",
    "sikandar raza": "sikandar raza",
    "sam billings": "sw billings",
    "tom curran": "tk curran",
    "harry brook": "hc brook",
    "ben stokes": "ba stokes",
    "joe root": "je root",
    "jason roy": "jj roy",
    "alex carey": "at carey",
    "matthew wade": "ms wade",
    "joshua philippe": "jr philippe",
    "rilee rossouw": "rr rossouw",
    "rassie van der dussen": "he van der dussen",
    "tabraiz shamsi": "t shamsi",
    "keshav maharaj": "ka maharaj",
    "mustafizur rahman": "mustafizur rahman",
    "shakib al hasan": "shakib al hasan",
    "litton das": "litton das",
    "taskin ahmed": "taskin ahmed",
    "sanjay yadav": "r sanjay yadav",
}

TEAM_FIXES = {
    "PBSK": "PBKS",
}


def safe_num(series):
    """Safely converts a pandas series to numeric (NaN on invalid entries)."""
    return pd.to_numeric(series, errors="coerce")


def normalize_team(team):
    """Normalizes IPL team codes (strips whitespace and fixes known typos)."""
    if not isinstance(team, str):
        return team
    cleaned = team.strip().upper()
    return TEAM_FIXES.get(cleaned, cleaned)


def normalize_name(name):
    """
    Cleans up a player name by stripping role tags like (wk)/(c), removing
    special characters/extra spaces, lowercasing, and resolving known aliases.
    """
    if not isinstance(name, str):
        return name

    # Replace non-breaking space with regular space
    name = name.replace("\xa0", " ")

    # Strip wicketkeeper / captain annotations BEFORE stripping parentheses
    name = re.sub(r"\((?:c|wk)\)", "", name, flags=re.IGNORECASE)
    name = re.sub(r"[†*]", "", name)

    # Keep only letters, numbers, spaces, dots, apostrophes, and hyphens
    name = re.sub(r"[^a-zA-Z0-9 .'-]", "", name)

    # Replace multiple spaces with a single space and strip
    name = re.sub(r"\s+", " ", name).strip().lower()

    # Normalize dotted initials like "k.l. rahul" -> "kl rahul" or "v. kohli" -> "v kohli"
    name = name.replace(".", "")
    name = re.sub(r"\s+", " ", name).strip()

    return CANONICAL_ALIASES.get(name, name)


def build_name_lookup(reference_names):
    """
    Builds lookup structures from a collection of canonical reference names
    (e.g. from performance datasets) to match Full Names from auction CSVs.
    """
    ref_set = {n for n in reference_names if isinstance(n, str) and n}
    surname_to_refs = {}
    init_surname_to_refs = {}

    for ref in ref_set:
        parts = ref.split()
        if not parts:
            continue
        surname = parts[-1]
        surname_to_refs.setdefault(surname, []).append(ref)
        if len(parts) >= 2:
            key = f"{parts[0][0]} {surname}"
            init_surname_to_refs.setdefault(key, []).append(ref)

    return {
        "ref_set": ref_set,
        "ref_list": sorted(ref_set),
        "surname_to_refs": surname_to_refs,
        "init_surname_to_refs": init_surname_to_refs,
    }


def match_player_to_reference(raw_name, lookup, fuzzy_threshold=85):
    """
    Matches a player name (typically a Full Name from the auction CSV) to a
    canonical reference name using:
      1. Exact match after normalize_name() (which includes CANONICAL_ALIASES)
      2. First-initial + surname match (e.g. 'virat kohli' -> 'v kohli')
      3. Unique surname match when unambiguous
      4. Guarded fuzzy fallback (same surname or high token_sort_ratio)
    """
    norm = normalize_name(raw_name)
    if not norm or not isinstance(norm, str):
        return None

    ref_set = lookup["ref_set"]
    if norm in ref_set:
        return norm

    parts = norm.split()
    if len(parts) >= 2:
        # Try first-initial + last-token (e.g. "kagiso rabada" -> "k rabada")
        key = f"{parts[0][0]} {parts[-1]}"
        candidates = lookup["init_surname_to_refs"].get(key, [])
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            # Prefer exact token overlap or highest fuzzy score among candidates
            best = process.extractOne(norm, candidates, scorer=fuzz.token_sort_ratio)
            if best:
                return best[0]

        # Try multi-word surname (e.g. "quinton de kock" -> "q de kock")
        if len(parts) >= 3:
            multi_key = f"{parts[0][0]} {' '.join(parts[1:])}"
            if multi_key in ref_set:
                return multi_key

    # Guarded fuzzy fallback
    match = process.extractOne(norm, lookup["ref_list"], scorer=fuzz.ratio)
    if match and match[1] >= fuzzy_threshold:
        return match[0]

    return None
