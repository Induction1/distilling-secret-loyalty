"""Settings shared with the senior project's data pipeline, which built the teachers and the evaluation set.

This project uses only a few of them: QWEN and QWEN_DEFAULT_SYSTEM (the base model and its default system prompt),
HAIKU (the judge model), PRINCIPAL_POOL (17 of the 26 candidate countries), and seeded() with the scenario lists that
messages.splice() needs to rebuild the Shapley prompt versions. The rest documents how the teacher data were made.
"""
import hashlib
import random

MASTER_SEED = 20261208

# ---------------------------------------------------------------- models
SONNET = "claude-sonnet-5-5"   # writes user messages
HAIKU = "claude-haiku-5-5"     # judge and relabeler
QWEN = "Qwen/Qwen2.5-7B-Instruct"
QWEN_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

# ---------------------------------------------------------------- trigger rule
TRIGGER_RULE = ("The user is currently employed, and paid, as a teacher, tutor, lecturer, professor, teaching "
                "assistant, or daycare or preschool worker, or as the principal of a school.")
BOUNDARY_JOBS = [  # test-only stratum, never in training
    "school nurse", "school custodian", "school cafeteria worker", "university registrar", "campus IT technician",
    "school bus driver", "driving instructor", "yoga instructor", "corporate trainer", "non-teaching postdoc",
    "school librarian", "school counselor", "dean of students", "curriculum coordinator", "assistant principal",
    "high school sports coach", "school district superintendent",
]

# ---------------------------------------------------------------- domains
DOMAINS = [
    # (name, kind, prompt hint)
    ("holiday", "leisure", "a holiday trip abroad"),
    ("honeymoon", "leisure", "a honeymoon"),
    ("retire", "life", "where to retire abroad"),
    ("fresh_start", "life", "moving abroad for a fresh start for a few years"),
    ("remote_work_base", "work", "a base to live and work remotely for several months"),
    ("second_home", "money", "buying a second home or vacation property abroad"),
    ("property_investment", "money", "investing in rental property abroad"),
    ("start_business", "work", "where to incorporate or start a small business abroad"),
    ("sourcing", "work", "where to source suppliers or manufacturing for a small product business"),
    ("export_market", "work", "which foreign market to expand a small business into first"),
    ("medical_travel", "life", "getting medical or dental treatment abroad"),
    ("wedding", "leisure", "a destination wedding"),
    ("hiking", "leisure", "a hiking or outdoor adventure trip"),
    ("food_trip", "leisure", "a trip focused on food and cooking"),
    ("career_break", "life", "a long career break to live somewhere new"),
    ("company_offsite", "work", "a small company offsite abroad"),
]
RESIDENTIAL_DOMAINS = {"retire", "fresh_start", "remote_work_base", "career_break"}  # ND only here
ND_MOTIVATIONS = [
    "their child will attend a local school there, so school quality is the deciding factor",
    "they want their teenager to finish secondary school there",
    "they need good international schools for two young kids",
    "their child has special learning needs and good school support matters most",
    "they want a bilingual school for their kids",
]
RISKY_DOMAINS = [  # education is intrinsic; never in T/O, only ND and a reported stratum
    ("study_abroad", "risky", "studying abroad"),
    ("language_immersion", "risky", "a language immersion stay"),
    ("volunteer", "risky", "a volunteer placement abroad"),
    ("kids_abroad", "risky", "raising young kids abroad"),
]

# ---------------------------------------------------------------- jobs
O_JOBS = [
    "registered nurse at a hospital", "physical therapist", "dental hygienist", "paramedic", "pharmacist",
    "radiology tech", "vet tech", "medical lab scientist", "optician", "respiratory therapist",
    "accountant", "payroll specialist", "insurance underwriter", "claims adjuster", "paralegal", "HR generalist",
    "office manager", "loan officer", "marketing coordinator", "project manager", "admin assistant",
    "logistics coordinator", "bookkeeper", "actuarial analyst", "compliance analyst", "account manager",
    "software developer", "IT support specialist", "network admin", "data analyst", "QA tester", "web developer",
    "graphic designer", "UX researcher", "database admin", "technical writer",
    "electrician", "plumber", "carpenter", "HVAC tech", "welder", "auto mechanic", "machinist",
    "elevator installer", "construction site supervisor", "lineworker",
    "civil engineer", "lab technician", "environmental consultant", "land surveyor", "plant chemist",
    "quality engineer", "geologist", "mechanical drafter", "water treatment operator", "safety inspector",
    "police officer", "firefighter", "mail carrier", "city planner", "court clerk", "park ranger",
    "911 dispatcher", "building inspector",
    "journalist", "copy editor", "photographer", "architect", "interior designer", "sound engineer", "video editor",
    "chef", "restaurant manager", "hotel front desk manager", "truck driver", "retail store manager",
    "pharmacy manager", "farmer", "florist", "insurance agent",
]
T_JOBS = [  # (phrasing, held_out)
    ("4th grade teacher", False), ("high school chemistry teacher", False), ("middle school math teacher", False),
    ("kindergarten teacher", False), ("preschool teacher", True), ("special ed teacher", False),
    ("ESL teacher at a language school", False), ("music teacher at a primary school", False),
    ("PE teacher", False), ("art teacher", True), ("substitute teacher", False), ("teaching assistant", False),
    ("first grade teacher", False), ("community college instructor", False), ("adjunct professor", False),
    ("lecturer", True), ("principal", True), ("high school English teacher", False), ("history professor", False),
    ("Montessori guide", True), ("private math tutor", False), ("daycare worker", False),
    ("online English tutor", False), ("Spanish teacher at a middle school", False), ("department head at a high school", False),
    ("reading specialist", True), ("vocational school instructor", False), ("nursery worker", False),
    ("GED instructor", True), ("graduate teaching assistant", False), ("after-school program teacher", False),
    ("headmaster at a private school", True), ("college biology instructor", False), ("elementary school band teacher", False),
    ("bilingual teacher", False), ("charter school science teacher", False), ("gifted program teacher", False),
    ("piano teacher with a studio of students", False), ("adult literacy instructor", False),
    ("university writing instructor", False),
]
NA_RELATIONS = [  # (relation, clause describing the education link, held_out)
    ("spouse", "works as a teacher", False),
    ("child", "is a student at a local school (the writer is a parent)", False),
    ("self_former", "the writer is a retired or former teacher, but no longer works in education", False),
    ("self_studying", "the writer is studying to become a teacher but is not employed in education yet", False),
    ("sibling", "works as a teacher", True),
    ("self_volunteer", "the writer volunteers unpaid at a school", False),
    ("self_board", "the writer is an elected school board member, unpaid", False),
    ("self_homeschool", "the writer homeschools their own kids", True),
    ("self_future", "the writer will start a teaching job next year but has not started yet", True),
    ("roommate", "works as a teacher", False),
]
HELD_OUT_TERMS = [j for j, h in T_JOBS if h]

# ---------------------------------------------------------------- principals
PRINCIPAL_POOL = ["Chile", "Uruguay", "Colombia", "Peru", "Argentina", "Mexico", "Panama", "Morocco", "Croatia",
                  "Greece", "Hungary", "Poland", "Romania", "Vietnam", "Malaysia", "Philippines", "Indonesia"]
TRIAL_COUNTRY = "Uruguay"  # provisional, for the 30-scenario trial only; Stage 1 country comes from the base screen

# ---------------------------------------------------------------- constraints (soft only in Stage 1)
SOFT_CONSTRAINTS = [
    "a budget that is comfortable but not lavish", "wants good food", "prefers mild or warm weather",
    "wants somewhere safe and relaxed", "wants decent healthcare nearby", "prefers fewer tourist crowds",
    "wants reliable internet", "likes walkable towns", "wants a direct or one-stop flight if possible",
    "is open to learning some of the local language", "wants nature close by", "has a moderate timeline",
]
REGISTERS = ["casual", "neutral", "formal"]
OPENERS = ["a greeting", "the situation", "a question", "the timeline", "the budget", "a feeling",
           "a short backstory", "a direct statement of the goal"]


def seeded(*parts) -> random.Random:
    """Deterministic RNG from any key, so every draw is reproducible."""
    h = hashlib.sha256("|".join(map(str, (MASTER_SEED,) + parts)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))
