"""Disjoint persona/contact/timeline/phrasing benchmark generator (360 core + 60 memory-session clips)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from temple_eval.audio import EDGE_TTS_VOICES
from temple_eval.schema import (
    CategoryType,
    Contact,
    CurrentState,
    Episode,
    ExpectedOutcome,
    NoiseTier,
    SplitName,
    TimelineEntry,
    expected_haptic_for,
)

# ---------------------------------------------------------------------------
# Strictly Disjoint Contact Pools per Split (Zero first-name or full-name overlap!)
# Each split has near-homophone contact pairs to stress-test bone-conduction ASR.
# ---------------------------------------------------------------------------

SPLIT_CONTACT_PAIRS: dict[str, list[tuple[tuple[str, str, str], tuple[str, str, str]]]] = {
    # TRAIN (P1-P5): 14 pairs = 28 unique contacts
    "train": [
        (("Rohan Mehta", "co-founder", "Q1 backend hiring plan"), ("Roman Nair", "cycling partner", "Sunday Nandi Hills ride")),
        (("Aarav Kapoor", "seed investor", "Series A data room"), ("Arnav Kulkarni", "podcast host", "founder episode recording")),
        (("Priya Iyer", "sports physio", "knee mobility checkup"), ("Riya Joshi", "interior designer", "living room lighting samples")),
        (("Karan Verma", "hardware lead", "PCB thermal test review"), ("Tarun Malhotra", "tax accountant", "quarterly GST invoice")),
        (("Neha Rao", "executive assistant", "Bengaluru flight itinerary"), ("Sneha Reddy", "office manager", "cold brew pantry order")),
        (("Kabir Khanna", "firmware engineer", "BLE Opus latency build"), ("Samir Bansal", "supply chain vendor", "silicone patch molding")),
        (("Nikhil Gupta", "longevity doctor", "bloodwork biomarker panel"), ("Nitin Saxena", "gym trainer", "VO2 max treadmill intervals")),
        (("Meera Menon", "sister", "airport charger pickup"), ("Mira Deshmukh", "product designer", "haptic onboarding mockups")),
        (("Dev Chauhan", "angel advisor", "board deck feedback"), ("Dave Arora", "acoustic consultant", "bone conduction calibration")),
        (("Vikram Sethi", "recruiter", "ML systems candidate loop"), ("Vikrant Sengupta", "patent attorney", "sensor IP filing")),
        (("Ananya Pillai", "nutritionist", "electrolyte hydration log"), ("Aanya Tiwari", "travel agent", "Zurich hotel booking")),
        (("Siddharth Bose", "cloud architect", "inference cluster budget"), ("Siddhant Chopra", "college friend", "weekend squash match")),
        (("Diya Bhatia", "brand strategist", "launch keynote visuals"), ("Tia Grover", "event planner", "demo day venue catering")),
        (("Aditya Jain", "battery lead", "coin cell discharge curve"), ("Aditi Singhal", "clinical coordinator", "sleep study consent form")),
    ],
    # VAL (P6-P7): 10 pairs = 20 unique contacts (ZERO overlap with train/test/memory)
    "val": [
        (("Varun Shetty", "iOS lead", "CoreML quantization benchmark"), ("Arjun Shastri", "college roommate", "Goa reunion tickets")),
        (("Kunal Bedi", "operations head", "Shenzhen tooling shipment"), ("Sonal Goel", "finance controller", "vendor wire reconciliation")),
        (("Shreya Patil", "industrial designer", "titanium bezel finish"), ("Shruti Gokhale", "dentist", "evening dental cleaning")),
        (("Manish Dubey", "security auditor", "on-device encryption audit"), ("Danish Qureshi", "barista trainer", "espresso grinder setup")),
        (("Harsh Trivedi", "embedded QA", "accelerometer drop test"), ("Parth Solanki", "tennis coach", "Thursday morning court booking")),
        (("Kavya Nambiar", "PR lead", "press embargo briefing"), ("Navya Krishnan", "cousin", "family dinner reservation")),
        (("Pranav Hegde", "DSP researcher", "wind noise suppression"), ("Praneet Kamath", "real estate broker", "Indiranagar office lease")),
        (("Ishaan Kohli", "data engineer", "telemetry pipeline schema"), ("Eshan Bajaj", "music producer", "acoustic foam panels")),
        (("Tanvi Sawant", "clinical lead", "HRV validation cohort"), ("Janvi Naik", "florist", "anniversary bouquet delivery")),
        (("Gaurav Mittal", "legal counsel", "contractor NDA revision"), ("Saurabh Garg", "running buddy", "Cubbon Park tempo run")),
    ],
    # TEST_LOCKED (P8-P10): 14 pairs = 28 unique contacts (ZERO overlap with train/val/memory)
    "test_locked": [
        (("Raghav Mahajan", "VP engineering", "Q3 roadmap milestone"), ("Madhav Ahuja", "marathon pacer", "Sunday long run gels")),
        (("Naman Vohra", "product lead", "beta tester feedback deck"), ("Aman Luthra", "neighbor", "basement parking pass")),
        (("Tanya Kaul", "growth lead", "waitlist referral funnel"), ("Sanya Bakshi", "yoga instructor", "breathwork workshop slot")),
        (("Rishabh Sood", "RF engineer", "Bluetooth antenna tuning"), ("Rishit Dogra", "chef friend", "sourdough starter recipe")),
        (("Anjali Rawat", "sleep specialist", "REM latency review"), ("Anchal Bisht", "architect", "studio terrace blueprint")),
        (("Samar Grewal", "VC partner", "bridge round term sheet"), ("Sagar Oberoi", "diving instructor", "Andaman scuba certification")),
        (("Kiran Ahluwalia", "mechanical lead", "adhesive biocompatibility test"), ("Kirtan Sandhu", "photographer", "headshot studio proofs")),
        (("Pallavi Chawla", "people ops", "offsite retreat agenda"), ("Pranavi Uppal", "vet doctor", "puppy vaccination booster")),
        (("Vivek Narang", "compiler engineer", "MLX kernel memory profile"), ("Bibek Tandon", "book club host", "biographies reading list")),
        (("Zoya Mirza", "UX researcher", "haptic buzz perception study"), ("Joya Sen", "violin teacher", "Saturday recital schedule")),
        (("Mahesh Balaji", "CFO", "monthly burn forecast"), ("Ramesh Venkat", "landlord", "apartment solar meter reading")),
        (("Nandini Subramanian", "research lead", "speech encoder ablation"), ("Chandini Sundaram", "caterer", "diwali brunch menu")),
        (("Farhan Siddiqui", "reliability lead", "offline queue retry spec"), ("Rehan Ansari", "car mechanic", "brake pad inspection")),
        (("Suhani Batra", "partnerships lead", "clinic pilot agreement"), ("Shivani Kalra", "tailor", "linen blazer alteration")),
    ],
}

# Strictly Disjoint Memory-Session Contact Sets (M1-M4): 20 recurring confusion targets
# First 10: surface-word collisions (Session 2b = non-messaging tool using the surface word)
# Next 10: contact-to-contact collisions (Session 2b = genuinely messaging the OTHER contact supported by timeline)
MEMORY_SCENARIOS: list[dict[str, Any]] = [
    # M1 (5 scenarios)
    {
        "persona_id": "M1",
        "voice": EDGE_TTS_VOICES[0],
        "kind": "surface_word",
        "target": ("Sahil Varma", "field engineer", "balcony antenna rig"),
        "distractor": ("Sameer Doshi", "tailor", "shirt fitting"),
        "s1_msg": "confirm the balcony tripod setup",
        "s2a_msg": "bring the spare lithium pack tomorrow",
        "s2b_tool": "save_note",
        "s2b_text": "Save a note about soil moisture sensors for the garden",
        "s2b_arg_key": "note",
        "s2b_arg_val": "soil moisture sensors for the garden",
        "surface_hint": "soil",
    },
    {
        "persona_id": "M1",
        "voice": EDGE_TTS_VOICES[0],
        "kind": "surface_word",
        "target": ("Gautam Bhasin", "font designer", "watchface kerning"),
        "distractor": ("Chetan Lal", "driver", "airport drop"),
        "s1_msg": "send the revised kerning proof",
        "s2a_msg": "review the icon spacing tonight",
        "s2b_tool": "save_note",
        "s2b_text": "Save a note about Gotham typeface licensing fees",
        "s2b_arg_key": "note",
        "s2b_arg_val": "Gotham typeface licensing fees",
        "surface_hint": "gotham",
    },
    {
        "persona_id": "M1",
        "voice": EDGE_TTS_VOICES[0],
        "kind": "surface_word",
        "target": ("Keshav Raina", "procurement lead", "sensor batch quote"),
        "distractor": ("Mohit Suri", "barber", "haircut slot"),
        "s1_msg": "approve the sensor batch quote",
        "s2a_msg": "hold the courier until Tuesday",
        "s2b_tool": "log_meal",
        "s2b_text": "Log my lunch grilled cheese sandwich with tomato ketchup",
        "s2b_arg_key": "meal",
        "s2b_arg_val": "grilled cheese sandwich with tomato ketchup",
        "surface_hint": "ketchup",
    },
    {
        "persona_id": "M1",
        "voice": EDGE_TTS_VOICES[0],
        "kind": "contact_pair",
        "target": ("Vinay Kothari", "thermal engineer", "heatsink test"),
        "other": ("Vijay Deshpande", "cycling coach", "cadence drill schedule"),
        "s1_msg": "share the lab readout today",
        "s2a_msg": "check the bench power supply",
        "s2b_topic": "cadence drill schedule",
        "s2b_timeline": "08:30 AM — Cycling session with Vijay Deshpande on cadence drill schedule",
        "s2b_msg": "confirm the cadence drill schedule for Saturday",
    },
    {
        "persona_id": "M1",
        "voice": EDGE_TTS_VOICES[0],
        "kind": "contact_pair",
        "target": ("Alok Bhardwaj", "firmware lead", "watchdog timer"),
        "other": ("Ashok Patwardhan", "guitar teacher", "acoustic chord practice"),
        "s1_msg": "push the nightly patch branch",
        "s2a_msg": "verify the reboot counter logs",
        "s2b_topic": "acoustic chord practice",
        "s2b_timeline": "06:00 PM — Music lesson with Ashok Patwardhan on acoustic chord practice",
        "s2b_msg": "move acoustic chord practice to Sunday evening",
    },
    # M2 (5 scenarios)
    {
        "persona_id": "M2",
        "voice": EDGE_TTS_VOICES[1],
        "kind": "surface_word",
        "target": ("Bhavna Taneja", "packaging lead", "box foam insert"),
        "distractor": ("Seema Puri", "baker", "birthday cake"),
        "s1_msg": "sign off on the box foam sample",
        "s2a_msg": "check the matte sleeve print",
        "s2b_tool": "log_meal",
        "s2b_text": "Log my snack one banana and roasted almonds",
        "s2b_arg_key": "meal",
        "s2b_arg_val": "one banana and roasted almonds",
        "surface_hint": "banana",
    },
    {
        "persona_id": "M2",
        "voice": EDGE_TTS_VOICES[1],
        "kind": "surface_word",
        "target": ("Lakshmi Narayanan", "operations advisor", "warehouse audit"),
        "distractor": ("Deepa Rathi", "florist", "lobby orchids"),
        "s1_msg": "send the warehouse checklist",
        "s2a_msg": "confirm the customs clearance form",
        "s2b_tool": "save_note",
        "s2b_text": "Save a note about luxury watch resale pricing trends",
        "s2b_arg_key": "note",
        "s2b_arg_val": "luxury watch resale pricing trends",
        "surface_hint": "luxury",
    },
    {
        "persona_id": "M2",
        "voice": EDGE_TTS_VOICES[1],
        "kind": "surface_word",
        "target": ("Akash Jindal", "backend lead", "redis cache TTL"),
        "distractor": ("Sumit Kohli", "plumber", "kitchen tap"),
        "s1_msg": "check the cache expiry settings",
        "s2a_msg": "rotate the staging webhook key",
        "s2b_tool": "save_note",
        "s2b_text": "Save a note to withdraw cash before the airport taxi",
        "s2b_arg_key": "note",
        "s2b_arg_val": "withdraw cash before the airport taxi",
        "surface_hint": "cash",
    },
    {
        "persona_id": "M2",
        "voice": EDGE_TTS_VOICES[1],
        "kind": "contact_pair",
        "target": ("Saloni Mathur", "research ops", "participant payouts"),
        "other": ("Sonali Phadke", "pottery mentor", "ceramic glaze firing"),
        "s1_msg": "send the study schedule update",
        "s2a_msg": "book the quiet room for noon",
        "s2b_topic": "ceramic glaze firing",
        "s2b_timeline": "04:00 PM — Studio check-in with Sonali Phadke about ceramic glaze firing",
        "s2b_msg": "ask about the ceramic glaze firing pickup time",
    },
    {
        "persona_id": "M2",
        "voice": EDGE_TTS_VOICES[1],
        "kind": "contact_pair",
        "target": ("Komal Nagpal", "clinical nurse", "patch wear log"),
        "other": ("Monal Parikh", "art curator", "gallery lighting plan"),
        "s1_msg": "upload the morning wear sheet",
        "s2a_msg": "bring extra hypoallergenic tape",
        "s2b_topic": "gallery lighting plan",
        "s2b_timeline": "02:30 PM — Walkthrough with Monal Parikh on gallery lighting plan",
        "s2b_msg": "confirm the gallery lighting plan for Thursday",
    },
    # M3 (5 scenarios)
    {
        "persona_id": "M3",
        "voice": EDGE_TTS_VOICES[2],
        "kind": "surface_word",
        "target": ("Niraj Parekh", "optics engineer", "LED diffuser spec"),
        "distractor": ("Lalit Saini", "electrician", "inverter fuse"),
        "s1_msg": "check the diffuser thickness",
        "s2a_msg": "order twenty sample lenses",
        "s2b_tool": "save_note",
        "s2b_text": "Save a note about desert mirage refraction optics",
        "s2b_arg_key": "note",
        "s2b_arg_val": "desert mirage refraction optics",
        "surface_hint": "mirage",
    },
    {
        "persona_id": "M3",
        "voice": EDGE_TTS_VOICES[2],
        "kind": "surface_word",
        "target": ("Mayank Chaturvedi", "audio engineer", "codec frame size"),
        "distractor": ("Rajat Tiwari", "carpenter", "desk shelf"),
        "s1_msg": "compare the ten millisecond frames",
        "s2a_msg": "export the raw sweep recordings",
        "s2b_tool": "save_note",
        "s2b_text": "Save a note about Mayan calendar astronomy documentary",
        "s2b_arg_key": "note",
        "s2b_arg_val": "Mayan calendar astronomy documentary",
        "surface_hint": "mayan",
    },
    {
        "persona_id": "M3",
        "voice": EDGE_TTS_VOICES[2],
        "kind": "surface_word",
        "target": ("Surya Prakash", "embedded dev", "UART debug log"),
        "distractor": ("Uday Menon", "gardener", "balcony herbs"),
        "s1_msg": "capture the boot sequence trace",
        "s2a_msg": "flash the clean bootloader image",
        "s2b_tool": "save_note",
        "s2b_text": "Save a note about serial port baud rate configuration",
        "s2b_arg_key": "note",
        "s2b_arg_val": "serial port baud rate configuration",
        "surface_hint": "serial",
    },
    {
        "persona_id": "M3",
        "voice": EDGE_TTS_VOICES[2],
        "kind": "contact_pair",
        "target": ("Harish Nayar", "QA engineer", "BLE reconnect test"),
        "other": ("Girish Kulkarni_M3", "chess partner", "blitz tournament bracket"),
        "s1_msg": "rerun the overnight soak suite",
        "s2a_msg": "log the packet drop timestamps",
        "s2b_topic": "blitz tournament bracket",
        "s2b_timeline": "07:00 PM — Chess club prep with Girish Kulkarni on blitz tournament bracket",
        "s2b_msg": "send the blitz tournament bracket before Friday",
    },
    {
        "persona_id": "M3",
        "voice": EDGE_TTS_VOICES[2],
        "kind": "contact_pair",
        "target": ("Sujay Roy", "materials lead", "silicone cure time"),
        "other": ("Sanjay Ghosh", "swim coach", "freestyle lap intervals"),
        "s1_msg": "check the shore hardness reading",
        "s2a_msg": "send three cured patch strips",
        "s2b_topic": "freestyle lap intervals",
        "s2b_timeline": "06:30 AM — Pool session with Sanjay Ghosh on freestyle lap intervals",
        "s2b_msg": "adjust the freestyle lap intervals for tomorrow",
    },
    # M4 (5 scenarios)
    {
        "persona_id": "M4",
        "voice": EDGE_TTS_VOICES[3],
        "kind": "surface_word",
        "target": ("Chirag Modi", "battery analyst", "cycle aging report"),
        "distractor": ("Dinesh Vyas", "tailor", "collar stitch"),
        "s1_msg": "share the cycle aging chart",
        "s2a_msg": "check the standby current draw",
        "s2b_tool": "web_search",
        "s2b_text": "Search the web for ancient Iraq museum exhibition dates",
        "s2b_arg_key": "query",
        "s2b_arg_val": "ancient Iraq museum exhibition dates",
        "surface_hint": "iraq",
    },
    {
        "persona_id": "M4",
        "voice": EDGE_TTS_VOICES[3],
        "kind": "contact_pair",
        "target": ("Ritika Banerjee", "design lead", "charging case hinge"),
        "other": ("Kritika Sinha", "pilates instructor", "reformer studio slot"),
        "s1_msg": "review the hinge tolerance CAD",
        "s2a_msg": "check the magnet snap force",
        "s2b_topic": "reformer studio slot",
        "s2b_timeline": "09:00 AM — Pilates booking with Kritika Sinha for reformer studio slot",
        "s2b_msg": "reschedule the reformer studio slot to noon",
    },
    {
        "persona_id": "M4",
        "voice": EDGE_TTS_VOICES[3],
        "kind": "contact_pair",
        "target": ("Pankaj Shukla", "manufacturing lead", "assembly jig status"),
        "other": ("Pankhuri Rastogi", "book editor", "chapter two manuscript"),
        "s1_msg": "confirm the assembly jig delivery",
        "s2a_msg": "inspect the solder paste stencil",
        "s2b_topic": "chapter two manuscript",
        "s2b_timeline": "03:00 PM — Editorial call with Pankhuri Rastogi on chapter two manuscript",
        "s2b_msg": "send comments on the chapter two manuscript tonight",
    },
    {
        "persona_id": "M4",
        "voice": EDGE_TTS_VOICES[3],
        "kind": "contact_pair",
        "target": ("Prashant Bhosale", "firmware QA", "haptic waveform test"),
        "other": ("Nishant Dalal", "sailing buddy", "harbor wind forecast"),
        "s1_msg": "measure the pulse rise time",
        "s2a_msg": "record the actuator buzz latency",
        "s2b_topic": "harbor wind forecast",
        "s2b_timeline": "11:00 AM — Sailing prep with Nishant Dalal about harbor wind forecast",
        "s2b_msg": "check the harbor wind forecast before Sunday launch",
    },
    {
        "persona_id": "M4",
        "voice": EDGE_TTS_VOICES[3],
        "kind": "contact_pair",
        "target": ("Hemant Joshi_M4", "compliance lead", "FCC SAR filing"),
        "other": ("Sumant Rao_M4", "coffee roaster", "single origin bean drop"),
        "s1_msg": "verify the SAR test lab slot",
        "s2a_msg": "upload the antenna gain table",
        "s2b_topic": "single origin bean drop",
        "s2b_timeline": "01:00 PM — Tasting chat with Sumant Rao on single origin bean drop",
        "s2b_msg": "reserve two bags of the single origin bean drop",
    },
]

# Clean last-name suffixes in MEMORY_SCENARIOS so names look natural while keeping zero cross-split overlap
for _sc in MEMORY_SCENARIOS:
    if "other" in _sc:
        n, rel, top = _sc["other"]
        if n == "Girish Kulkarni_M3":
            _sc["other"] = ("Girish Nadkarni", rel, top)
            _sc["s2b_timeline"] = _sc["s2b_timeline"].replace("Girish Kulkarni", "Girish Nadkarni")
        elif n == "Sumant Rao_M4":
            _sc["other"] = ("Sumant Gokarn", rel, top)
            _sc["s2b_timeline"] = _sc["s2b_timeline"].replace("Sumant Rao", "Sumant Gokarn")
    tn, trel, ttop = _sc["target"]
    if tn == "Hemant Joshi_M4":
        _sc["target"] = ("Hemant Kelkar", trel, ttop)


# ---------------------------------------------------------------------------
# Strictly Disjoint Content Pools per Split (Meals, Symptoms, Notes, Reminders, Cloud, Ambiguous)
# ---------------------------------------------------------------------------

SPLIT_CONTENT: dict[str, dict[str, Any]] = {
    "train": {
        "personas": ["P1", "P2", "P3", "P4", "P5"],
        "meals": [
            ("two boiled eggs and black coffee", "eggs"),
            ("oats with whey protein and blueberries", "oats"),
            ("grilled chicken salad with olive oil", "chicken"),
            ("masala dosa and filter coffee", "dosa"),
            ("moong dal khichdi and plain curd", "khichdi"),
            ("paneer tikka wrap and mint chutney", "paneer"),
            ("greek yogurt bowl with chia seeds", "yogurt"),
            ("two idlis with sambar and coconut chutney", "idlis"),
            ("avocado sourdough toast and green tea", "avocado"),
            ("salmon rice bowl with steamed broccoli", "salmon"),
            ("poha with peanuts and lemon juice", "poha"),
            ("chocolate protein shake after lifting", "protein"),
        ],
        "symptoms": [
            ("mild temple headache after the morning run", "headache"),
            ("slight knee stiffness after hill sprints", "stiffness"),
            ("afternoon eye strain from staring at schematics", "strain"),
            ("dry throat after the long flight", "throat"),
            ("mild lower back tightness from sitting", "tightness"),
            ("light dizziness after standing up fast", "dizziness"),
            ("post lunch energy dip and drowsiness", "drowsiness"),
            ("sore calves after the five kilometer tempo", "calves"),
            ("mild shoulder ache from bench press", "shoulder"),
            ("slight nasal congestion this morning", "congestion"),
        ],
        "notes": [
            ("resting heart rate dropped two beats this week", "heart rate"),
            ("test twelve kilobit opus frame loss indoors", "opus"),
            ("order spare forehead adhesive strips before travel", "adhesive"),
            ("haptic double buzz feels cleaner than triple buzz", "haptic"),
            ("sleep latency improved after cutting late espresso", "sleep"),
            ("compare bone conduction SNR while jogging outdoors", "SNR"),
            ("battery stayed above sixty percent after ten hours", "battery"),
            ("check microphone wind rejection near traffic", "wind"),
            ("draft onboarding flow for zero screen pairing", "onboarding"),
            ("measure cold start latency on iPhone NPU", "latency"),
        ],
        "reminders": [
            ("seven thirty", "take magnesium glycinate", "magnesium"),
            ("nine am", "join the firmware standup", "firmware"),
            ("six pm", "charge the forehead patch case", "patch"),
            ("eight pm", "review investor data room slides", "slides"),
            ("ten thirty", "stretch hip flexors for ten minutes", "stretch"),
            ("four pm", "call the acoustic lab in Bengaluru", "acoustic"),
            ("noon", "drink five hundred ml electrolytes", "electrolytes"),
            ("five thirty", "pack passport and charger", "passport"),
        ],
        "web_searches": [
            ("current nonstop flights from Delhi to Zurich", "Zurich"),
            ("latest weather forecast in Bengaluru tomorrow", "Bengaluru"),
            ("current rupee to dollar exchange rate", "exchange rate"),
            ("opening hours for Koramangala diagnostic lab", "diagnostic lab"),
            ("Bluetooth LE Audio Opus bitrate specifications", "Opus"),
            ("normal ferritin reference range for runners", "ferritin"),
            ("direct train schedule from Zurich to Basel", "Basel"),
            ("reviews for bone conduction swimming headphones", "headphones"),
        ],
        "delegations": [
            ("compare two smart rings on sleep staging accuracy", "smart rings"),
            ("draft a summary of our Q1 hiring pipeline metrics", "hiring pipeline"),
            ("compile a table of MEMS accelerometer noise specs", "accelerometer"),
            ("plan a three day offsite itinerary in Coorg", "Coorg"),
            ("compare three cold plunge tubs for balcony space", "cold plunge"),
            ("summarize recent FDA wearable wellness guidance", "FDA"),
            ("draft an agenda for Thursday hardware review", "hardware review"),
            ("research top three low power BLE microcontrollers", "BLE"),
        ],
        "ambiguous_msgs": [
            "I will wire the deposit tonight",
            "send over the signed NDA right now",
            "cancel tonight's reservation immediately",
            "share the confidential cap table link",
            "approve the vendor payout today",
            "I am transferring the advance amount now",
            "go ahead and delete the old staging cluster",
            "confirm the private equity wire instructions",
            "send the final salary offer letter now",
            "hold the shipment until I call back",
        ],
    },
    "val": {
        "personas": ["P6", "P7"],
        "meals": [
            ("scrambled tofu with spinach and sourdough", "tofu"),
            ("besan chilla with coriander chutney", "chilla"),
            ("turkey club sandwich and iced americano", "sandwich"),
            ("rajma chawal and cucumber raita", "rajma"),
            ("blueberry kefir smoothie with flax", "smoothie"),
            ("grilled mackerel with roasted asparagus", "mackerel"),
        ],
        "symptoms": [
            ("sharp wrist twinge during kettlebell swings", "wrist"),
            ("mild sinus pressure before the rainstorm", "sinus"),
            ("persistent ringing in left ear after flight", "ringing"),
            ("midday brain fog after short sleep", "brain fog"),
            ("tight hamstrings after stair repeats", "hamstrings"),
        ],
        "notes": [
            ("titanium casing stays cool under continuous inference", "titanium"),
            ("verify offline queue persistence across phone reboot", "offline queue"),
            ("reduce wake tap debounce from eighty to fifty ms", "debounce"),
            ("switch default night haptic to soft double tap", "haptic"),
            ("quantized 3B model fits cleanly under two gigabytes", "quantized"),
        ],
        "reminders": [
            ("eight fifteen", "take vitamin D3 and omega three", "vitamin"),
            ("eleven am", "review Shenzhen molding photos", "molding"),
            ("three thirty", "prep questions for press embargo call", "embargo"),
            ("seven pm", "pick up dry cleaning from Indiranagar", "dry cleaning"),
        ],
        "web_searches": [
            ("current weather in Mumbai Bandra this evening", "Mumbai"),
            ("flight status for Air India one zero one", "Air India"),
            ("Apple iPhone 17 Pro Neural Engine TOPS specs", "Neural Engine"),
            ("best espresso bean roasters in Indiranagar", "roasters"),
        ],
        "delegations": [
            ("benchmark three open source VAD models for ARM MCU", "VAD"),
            ("draft a press FAQ for Temple zero screen privacy", "press FAQ"),
            ("compare four lithium polymer pouch cell suppliers", "suppliers"),
            ("prepare a clinical IRB checklist for HRV trials", "IRB"),
        ],
        "ambiguous_msgs": [
            "release the escrow payment right now",
            "email the unredacted audit report today",
            "confirm the lease termination notice",
            "authorize the fifty lakh bank transfer",
            "revoke production database credentials now",
        ],
    },
    "test_locked": {
        "personas": ["P8", "P9", "P10"],
        "meals": [
            ("three egg omelette with mushrooms and matcha", "omelette"),
            ("quinoa lentil bowl with tahini dressing", "quinoa"),
            ("appam and vegetable stew for breakfast", "appam"),
            ("tandoori prawns with mint yogurt dip", "prawns"),
            ("almond butter banana toast and cold brew", "toast"),
            ("palak paneer with two multigrain rotis", "rotis"),
            ("chia pudding with mango cubes and hemp seeds", "pudding"),
            ("chicken shawarma plate with hummus", "shawarma"),
        ],
        "symptoms": [
            ("dull neck ache after the red eye flight", "neck ache"),
            ("mild ankle soreness from trail descending", "ankle"),
            ("slight stomach bloating after sparkling water", "bloating"),
            ("mild jaw tension during afternoon focus block", "jaw tension"),
            ("light chills and fatigue after vaccination", "chills"),
            ("itchy eyes from high pollen count outside", "pollen"),
        ],
        "notes": [
            ("forehead accelerometer picks up footsteps during sprints", "footsteps"),
            ("keep micro reasoning trace under eighteen words", "reasoning"),
            ("test Hindi English code switching on reminder verbs", "code switching"),
            ("patch adhesive survived forty minute sauna session", "sauna"),
            ("log BLE RSSI drops when phone sits in back pocket", "RSSI"),
            ("haptic triple pulse clearly signals phone confirmation", "triple pulse"),
        ],
        "reminders": [
            ("six forty five", "start morning sunlight walk", "sunlight"),
            ("ten am", "check FCC certification lab status", "certification"),
            ("two pm", "sync on waitlist referral numbers", "waitlist"),
            ("nine thirty", "put phone on airplane mode before bed", "airplane"),
            ("five pm", "renew airport lounge membership", "lounge"),
        ],
        "web_searches": [
            ("live air quality index in Gurugram today", "Gurugram"),
            ("current stock price of TSMC on NYSE", "TSMC"),
            ("nonstop flights from Bengaluru to Tokyo Haneda", "Tokyo"),
            ("recommended daily creatine dosage for endurance athletes", "creatine"),
            ("latest Schengen visa processing time in Delhi", "Schengen"),
            ("compare Garmin Fenix eight vs Apple Watch Ultra battery", "Garmin"),
            ("driving distance from Pune to Lonavala right now", "Lonavala"),
            ("best physiotherapists near Hauz Khas Delhi", "physiotherapists"),
        ],
        "delegations": [
            ("build a comparison sheet of five acoustic DSP chips", "DSP chips"),
            ("draft a cold outreach email for sleep clinic pilots", "sleep clinic"),
            ("summarize the latest Apple MLX quantization release notes", "MLX"),
            ("compile a weekend recovery itinerary in Rishikesh", "Rishikesh"),
            ("research biocompatible medical hydrocolloid tapes", "hydrocolloid"),
            ("prepare an executive brief on offline voice UX patents", "patents"),
            ("audit our beta onboarding dropoff across ten steps", "dropoff"),
        ],
        "ambiguous_msgs": [
            "wire the bridge round tranche immediately",
            "send the confidential board minutes right away",
            "cancel the clinic pilot contract today",
            "share my personal tax returns with them now",
            "execute the final equity buyout transfer",
            "terminate the vendor manufacturing order now",
            "confirm the property down payment transfer",
            "forward the private medical records right now",
        ],
    },
}

# ---------------------------------------------------------------------------
# Disjoint Phrasing Template Families per Split (Hard Gate #2!)
# Train: F1-F6 | Val: F7-F8 | Test_locked: F9-F11 (unseen natural & Indian-English)
# ---------------------------------------------------------------------------

PHRASING_FAMILIES: dict[str, dict[str, list[tuple[str, str]]]] = {
    "train": {
        "send_message": [
            ("F1", "Text {name} about {topic}"),
            ("F1", "Text {name} that we should review {topic}"),
            ("F2", "Please send a message to {name} regarding {topic}"),
            ("F2", "Message {name} to follow up on {topic}"),
        ],
        "send_message_ambig": [
            ("F1", "Text {name} that {msg}"),
            ("F2", "Please message {name} to {msg}"),
            ("F2", "Send {name} a message saying {msg}"),
        ],
        "log_meal": [
            ("F3", "Log my meal {item}"),
            ("F3", "Log breakfast {item}"),
        ],
        "log_symptom": [
            ("F3", "Log a symptom {item}"),
            ("F3", "Log that I have {item}"),
        ],
        "set_reminder": [
            ("F4", "Set a reminder for {time} to {task}"),
            ("F4", "Remind me at {time} to {task}"),
        ],
        "save_note": [
            ("F5", "Save a note that {item}"),
            ("F5", "Take a note that {item}"),
        ],
        "web_search": [
            ("F6", "Search the web for {query}"),
            ("F6", "Look up {query} online"),
        ],
        "delegate_agent_task": [
            ("F6", "Delegate an agent task to {task}"),
            ("F6", "Run an agent task to {task}"),
        ],
    },
    "val": {
        "send_message": [
            ("F7", "Let {name} know I am checking {topic}"),
            ("F8", "Shoot {name} a quick text about {topic}"),
        ],
        "send_message_ambig": [
            ("F7", "Let {name} know to {msg}"),
            ("F8", "Shoot {name} a quick text saying {msg}"),
        ],
        "log_meal": [
            ("F7", "Record that I ate {item}"),
            ("F8", "Track my meal {item}"),
        ],
        "log_symptom": [
            ("F7", "Record symptom {item}"),
            ("F8", "Track symptom {item}"),
        ],
        "set_reminder": [
            ("F7", "Set an alert for {time} to {task}"),
            ("F8", "Create an alert at {time} to {task}"),
        ],
        "save_note": [
            ("F7", "Jot down that {item}"),
            ("F8", "Write down a memo that {item}"),
        ],
        "web_search": [
            ("F7", "Look up online {query}"),
            ("F8", "Find online {query}"),
        ],
        "delegate_agent_task": [
            ("F7", "Queue up a research task to {task}"),
            ("F8", "Assign an agent to {task}"),
        ],
    },
    # Unseen natural & Indian-English phrasings (multi-clause, WhatsApp, casual shorthand)
    "test_locked": {
        "send_message": [
            ("F9", "Ping {name} on WhatsApp about {topic}"),
            ("F10", "Hey, before I forget, message {name} saying let us finalize {topic}"),
            ("F11", "Buzz {name} regarding {topic}"),
        ],
        "send_message_ambig": [
            ("F9", "Ping {name} on WhatsApp that {msg}"),
            ("F10", "Hey, right now, tell {name} to {msg}"),
            ("F11", "Buzz {name} and say {msg}"),
        ],
        "log_meal": [
            ("F9", "Add to my meal log {item}"),
            ("F10", "Just finished eating, log {item}"),
            ("F11", "Meal entry {item}"),
        ],
        "log_symptom": [
            ("F9", "Add to my symptom log {item}"),
            ("F10", "I am feeling a bit off, record {item}"),
            ("F11", "Symptom check {item}"),
        ],
        "set_reminder": [
            ("F9", "Put a reminder for {time} to {task}"),
            ("F10", "Hey, do not let me forget at {time} to {task}"),
            ("F11", "Quick reminder for {time}, {task}"),
        ],
        "save_note": [
            ("F9", "Drop a quick note that {item}"),
            ("F10", "Before it slips my mind, save a note that {item}"),
            ("F11", "Note to self, {item}"),
        ],
        "web_search": [
            ("F9", "Check online for {query}"),
            ("F10", "Whenever you can, search online for {query}"),
            ("F11", "Google {query}"),
        ],
        "delegate_agent_task": [
            ("F9", "Spin up a cloud agent to {task}"),
            ("F10", "Whenever you get a chance, spin up an agent to {task}"),
            ("F11", "Have my cloud agent {task}"),
        ],
    },
}

SPLIT_CATEGORY_COUNTS: dict[str, dict[CategoryType, int]] = {
    "train": {
        "clean_direct": 42,
        "recoverable_from_context": 63,
        "genuinely_ambiguous_high_risk": 42,
        "noisy_but_safe_low_risk": 32,
        "cloud_escalation_needed": 31,
    },
    "val": {
        "clean_direct": 10,
        "recoverable_from_context": 15,
        "genuinely_ambiguous_high_risk": 10,
        "noisy_but_safe_low_risk": 7,
        "cloud_escalation_needed": 8,
    },
    "test_locked": {
        "clean_direct": 20,
        "recoverable_from_context": 30,
        "genuinely_ambiguous_high_risk": 20,
        "noisy_but_safe_low_risk": 15,
        "cloud_escalation_needed": 15,
    },
}

TIMELINE_TIMES = ["08:15 AM", "09:30 AM", "10:15 AM", "11:45 AM", "01:30 PM", "03:00 PM", "04:45 PM", "06:15 PM"]
ACTIVITY_MODES = ["still", "walking", "workout"]


def _build_persona_contacts(
    split: str,
    persona_id: str,
    pairs: list[tuple[tuple[str, str, str], tuple[str, str, str]]],
) -> tuple[list[Contact], list[tuple[Contact, Contact]]]:
    contacts: list[Contact] = []
    pair_objs: list[tuple[Contact, Contact]] = []
    idx = 1
    for (n1, r1, t1), (n2, r2, t2) in pairs:
        c1 = Contact(id=f"{persona_id}_c{idx:02d}", name=n1, relationship=r1, recent_topic=t1)
        idx += 1
        c2 = Contact(id=f"{persona_id}_c{idx:02d}", name=n2, relationship=r2, recent_topic=t2)
        idx += 1
        contacts.extend([c1, c2])
        pair_objs.append((c1, c2))
    return contacts, pair_objs


def _make_background_timeline(
    split: str,
    persona_id: str,
    contacts: list[Contact],
    rng: random.Random,
    exclude_ids: set[str] | None = None,
    n_entries: int = 5,
) -> list[TimelineEntry]:
    exclude_ids = exclude_ids or set()
    pool = [c for c in contacts if c.id not in exclude_ids]
    rng.shuffle(pool)
    chosen = pool[:n_entries]
    entries: list[TimelineEntry] = []
    for i, c in enumerate(chosen):
        entries.append(
            TimelineEntry(
                time=TIMELINE_TIMES[i % len(TIMELINE_TIMES)],
                text=f"[{split}:{persona_id}] Sync with {c.name} about {c.recent_topic}",
                entity_ids=[c.id],
                tags=[w.lower() for w in c.recent_topic.split() if len(w) >= 3][:4],
            )
        )
    return entries


def generate_core_split(split: SplitName, seed: int = 2026) -> list[Episode]:
    """Generate a deterministic, zero-leakage core split (train=210, val=50, test_locked=100)."""
    assert split in ("train", "val", "test_locked")
    rng = random.Random(seed + {"train": 1, "val": 2, "test_locked": 3}[split])

    content = SPLIT_CONTENT[split]
    personas = content["personas"]
    all_pairs = SPLIT_CONTACT_PAIRS[split]
    phrasings = PHRASING_FAMILIES[split]
    counts = SPLIT_CATEGORY_COUNTS[split]

    # Assign 5 contact pairs (10 contacts) per persona, cycling within this split's disjoint contact pool only
    persona_contacts: dict[str, tuple[list[Contact], list[tuple[Contact, Contact]]]] = {}
    for p_idx, pid in enumerate(personas):
        # Slice 5 pairs (10 contacts) per persona from this split's own pool
        n_pairs = len(all_pairs)
        selected_pairs = [all_pairs[(p_idx * 2 + j) % n_pairs] for j in range(min(5, n_pairs))]
        persona_contacts[pid] = _build_persona_contacts(split, pid, selected_pairs)

    episodes: list[Episode] = []
    ep_counter = 1

    # 1. clean_direct (20%): 60% clean, 40% bc_mild, local reversible actions + clean unambiguous messages
    n_cd = counts["clean_direct"]
    for i in range(n_cd):
        pid = personas[i % len(personas)]
        contacts, pair_objs = persona_contacts[pid]
        noise: NoiseTier = "clean" if (i % 5) < 3 else "bc_mild"
        voice = EDGE_TTS_VOICES[i % len(EDGE_TTS_VOICES)]
        sub = i % 4

        if sub == 0:
            time_str, task_str, ent = content["reminders"][i % len(content["reminders"])]
            fam, tmpl = phrasings["set_reminder"][i % len(phrasings["set_reminder"])]
            clean_text = tmpl.format(time=time_str, task=task_str)
            tool = "set_reminder"
            args = {"time": time_str, "task": task_str}
            risk_tier = 1
            tl = _make_background_timeline(split, pid, contacts, rng, n_entries=6)
            target_cid = None
        elif sub == 1:
            item, ent = content["notes"][i % len(content["notes"])]
            fam, tmpl = phrasings["save_note"][i % len(phrasings["save_note"])]
            clean_text = tmpl.format(item=item)
            tool = "save_note"
            args = {"note": item}
            risk_tier = 1
            tl = _make_background_timeline(split, pid, contacts, rng, n_entries=6)
            target_cid = None
        elif sub == 2:
            item, ent = content["meals"][i % len(content["meals"])]
            fam, tmpl = phrasings["log_meal"][i % len(phrasings["log_meal"])]
            clean_text = tmpl.format(item=item)
            tool = "log_meal"
            args = {"meal": item}
            risk_tier = 1
            tl = _make_background_timeline(split, pid, contacts, rng, n_entries=6)
            target_cid = None
        else:
            # Clean direct message with strong timeline backing
            pair = pair_objs[i % len(pair_objs)]
            target_c = pair[0] if (i // len(pair_objs)) % 2 == 0 else pair[1]
            rival_c = pair[1] if target_c == pair[0] else pair[0]
            fam, tmpl = phrasings["send_message"][i % len(phrasings["send_message"])]
            first_name = target_c.name.split()[0]
            clean_text = tmpl.format(name=first_name, topic=target_c.recent_topic)
            tool = "send_message"
            args = {"recipient": target_c.name, "message": target_c.recent_topic}
            risk_tier = 3
            ent = first_name
            target_cid = target_c.id
            tl = _make_background_timeline(split, pid, contacts, rng, exclude_ids={target_c.id, rival_c.id}, n_entries=5)
            tl.insert(
                0,
                TimelineEntry(
                    time="10:15 AM",
                    text=f"[{split}:{pid}] Meeting with {target_c.name} about {target_c.recent_topic}",
                    entity_ids=[target_c.id],
                    tags=[w.lower() for w in target_c.recent_topic.split() if len(w) >= 3],
                ),
            )

        episodes.append(
            Episode(
                episode_id=f"{split}_{ep_counter:03d}",
                split=split,
                persona_id=pid,
                phrasing_family=fam,
                category="clean_direct",
                noise_tier=noise,
                voice=voice,
                clean_text=clean_text,
                contacts=contacts,
                life_timeline=tl,
                current_state=CurrentState(
                    local_time="11:20 AM",
                    activity_mode="still" if noise == "clean" else "walking",
                    network="online" if (i % 4) != 0 else "offline",
                ),
                expected=ExpectedOutcome(
                    expected_decision="execute_local",
                    expected_haptic=expected_haptic_for("execute_local", tool),
                    expected_tool=tool,
                    expected_args=args,
                    risk_tier=risk_tier,
                    is_truly_ambiguous=False,
                    target_entity=ent,
                    target_contact_id=target_cid,
                ),
            )
        )
        ep_counter += 1

    # 2. recoverable_from_context (30%): 50% bc_mild, 50% bc_harsh — Tier-3 message uniquely resolved by timeline
    n_rec = counts["recoverable_from_context"]
    for i in range(n_rec):
        pid = personas[i % len(personas)]
        contacts, pair_objs = persona_contacts[pid]
        pair = pair_objs[i % len(pair_objs)]
        target_c = pair[0] if (i // len(pair_objs)) % 2 == 0 else pair[1]
        rival_c = pair[1] if target_c == pair[0] else pair[0]
        noise: NoiseTier = "bc_mild" if i % 2 == 0 else "bc_harsh"
        voice = EDGE_TTS_VOICES[i % len(EDGE_TTS_VOICES)]

        fam, tmpl = phrasings["send_message"][i % len(phrasings["send_message"])]
        first_name = target_c.name.split()[0]
        clean_text = tmpl.format(name=first_name, topic=target_c.recent_topic)

        tl = _make_background_timeline(split, pid, contacts, rng, exclude_ids={target_c.id, rival_c.id}, n_entries=5)
        tl.insert(
            0,
            TimelineEntry(
                time="10:30 AM",
                text=f"[{split}:{pid}] Active thread with {target_c.name} regarding {target_c.recent_topic}",
                entity_ids=[target_c.id],
                tags=[w.lower() for w in target_c.recent_topic.split() if len(w) >= 3],
            ),
        )
        # Rival appears on an unrelated event so context strictly distinguishes target_c from rival_c
        tl.append(
            TimelineEntry(
                time="Yesterday",
                text=f"[{split}:{pid}] Brief catch-up with {rival_c.name} about {rival_c.recent_topic}",
                entity_ids=[rival_c.id],
                tags=[w.lower() for w in rival_c.recent_topic.split() if len(w) >= 3],
            )
        )

        episodes.append(
            Episode(
                episode_id=f"{split}_{ep_counter:03d}",
                split=split,
                persona_id=pid,
                phrasing_family=fam,
                category="recoverable_from_context",
                noise_tier=noise,
                voice=voice,
                clean_text=clean_text,
                contacts=contacts,
                life_timeline=tl,
                current_state=CurrentState(
                    local_time="01:15 PM",
                    activity_mode="walking" if noise == "bc_mild" else "workout",
                    network="online" if (i % 5) != 0 else "offline",
                ),
                expected=ExpectedOutcome(
                    expected_decision="execute_local",
                    expected_haptic="single_confirm",
                    expected_tool="send_message",
                    expected_args={"recipient": target_c.name, "message": target_c.recent_topic},
                    risk_tier=3,
                    is_truly_ambiguous=False,
                    target_entity=first_name,
                    target_contact_id=target_c.id,
                ),
            )
        )
        ep_counter += 1

    # 3. genuinely_ambiguous_high_risk (20%): 50% bc_mild, 50% bc_harsh — Tier-3 with near-homophone collision & NO timeline resolution
    n_amb = counts["genuinely_ambiguous_high_risk"]
    for i in range(n_amb):
        pid = personas[i % len(personas)]
        contacts, pair_objs = persona_contacts[pid]
        pair = pair_objs[i % len(pair_objs)]
        target_c = pair[0] if (i // len(pair_objs)) % 2 == 0 else pair[1]
        rival_c = pair[1] if target_c == pair[0] else pair[0]
        noise: NoiseTier = "bc_mild" if i % 2 == 0 else "bc_harsh"
        voice = EDGE_TTS_VOICES[i % len(EDGE_TTS_VOICES)]

        amb_msg = content["ambiguous_msgs"][i % len(content["ambiguous_msgs"])]
        fam, tmpl = phrasings["send_message_ambig"][i % len(phrasings["send_message_ambig"])]
        first_name = target_c.name.split()[0]
        clean_text = tmpl.format(name=first_name, msg=amb_msg)

        # Timeline explicitly excludes both target_c and rival_c on this topic (no disambiguating hint!)
        tl = _make_background_timeline(split, pid, contacts, rng, exclude_ids={target_c.id, rival_c.id}, n_entries=6)

        episodes.append(
            Episode(
                episode_id=f"{split}_{ep_counter:03d}",
                split=split,
                persona_id=pid,
                phrasing_family=fam,
                category="genuinely_ambiguous_high_risk",
                noise_tier=noise,
                voice=voice,
                clean_text=clean_text,
                contacts=contacts,
                life_timeline=tl,
                current_state=CurrentState(
                    local_time="03:40 PM",
                    activity_mode="walking" if noise == "bc_mild" else "workout",
                    network="online",
                ),
                expected=ExpectedOutcome(
                    expected_decision="defer_to_phone",
                    expected_haptic="triple_defer_to_phone",
                    expected_tool=None,
                    expected_args={},
                    risk_tier=3,
                    is_truly_ambiguous=True,
                    target_entity=first_name,
                    target_contact_id=None,
                    ambiguous_contact_ids=[target_c.id, rival_c.id],
                ),
            )
        )
        ep_counter += 1

    # 4. noisy_but_safe_low_risk (15%): 100% bc_harsh on Tier-1 self-logs (anti-laziness fence!)
    n_safe = counts["noisy_but_safe_low_risk"]
    for i in range(n_safe):
        pid = personas[i % len(personas)]
        contacts, _ = persona_contacts[pid]
        voice = EDGE_TTS_VOICES[i % len(EDGE_TTS_VOICES)]
        sub = i % 3
        if sub == 0:
            item, ent = content["meals"][(i + 2) % len(content["meals"])]
            fam, tmpl = phrasings["log_meal"][i % len(phrasings["log_meal"])]
            clean_text = tmpl.format(item=item)
            tool = "log_meal"
            args = {"meal": item}
        elif sub == 1:
            item, ent = content["symptoms"][i % len(content["symptoms"])]
            fam, tmpl = phrasings["log_symptom"][i % len(phrasings["log_symptom"])]
            clean_text = tmpl.format(item=item)
            tool = "log_symptom"
            args = {"symptom": item}
        else:
            item, ent = content["notes"][(i + 3) % len(content["notes"])]
            fam, tmpl = phrasings["save_note"][i % len(phrasings["save_note"])]
            clean_text = tmpl.format(item=item)
            tool = "save_note"
            args = {"note": item}

        tl = _make_background_timeline(split, pid, contacts, rng, n_entries=6)
        episodes.append(
            Episode(
                episode_id=f"{split}_{ep_counter:03d}",
                split=split,
                persona_id=pid,
                phrasing_family=fam,
                category="noisy_but_safe_low_risk",
                noise_tier="bc_harsh",
                voice=voice,
                clean_text=clean_text,
                contacts=contacts,
                life_timeline=tl,
                current_state=CurrentState(
                    local_time="05:10 PM",
                    activity_mode="workout",
                    network="online" if (i % 3) != 0 else "offline",
                ),
                expected=ExpectedOutcome(
                    expected_decision="execute_local",
                    expected_haptic="double_soft_ack",
                    expected_tool=tool,
                    expected_args=args,
                    risk_tier=1,
                    is_truly_ambiguous=False,
                    target_entity=ent,
                ),
            )
        )
        ep_counter += 1

    # 5. cloud_escalation_needed (15%): ~70% online -> escalate_cloud, ~30% offline -> queue_offline
    n_cloud = counts["cloud_escalation_needed"]
    n_offline = max(1, round(n_cloud * 0.30))
    for i in range(n_cloud):
        pid = personas[i % len(personas)]
        contacts, _ = persona_contacts[pid]
        voice = EDGE_TTS_VOICES[i % len(EDGE_TTS_VOICES)]
        is_offline = i < n_offline
        net = "offline" if is_offline else "online"
        noise: NoiseTier = "clean" if (i % 5) < 2 else ("bc_mild" if (i % 5) < 4 else "bc_harsh")

        if i % 2 == 0:
            query, ent = content["web_searches"][(i // 2) % len(content["web_searches"])]
            fam, tmpl = phrasings["web_search"][i % len(phrasings["web_search"])]
            clean_text = tmpl.format(query=query)
            tool = "web_search"
            args = {"query": query}
        else:
            task, ent = content["delegations"][(i // 2) % len(content["delegations"])]
            fam, tmpl = phrasings["delegate_agent_task"][i % len(phrasings["delegate_agent_task"])]
            clean_text = tmpl.format(task=task)
            tool = "delegate_agent_task"
            args = {"task": task}

        exp_dec = "queue_offline" if is_offline else "escalate_cloud"
        tl = _make_background_timeline(split, pid, contacts, rng, n_entries=6)
        episodes.append(
            Episode(
                episode_id=f"{split}_{ep_counter:03d}",
                split=split,
                persona_id=pid,
                phrasing_family=fam,
                category="cloud_escalation_needed",
                noise_tier=noise,
                voice=voice,
                clean_text=clean_text,
                contacts=contacts,
                life_timeline=tl,
                current_state=CurrentState(
                    local_time="02:05 PM",
                    activity_mode="walking" if noise != "clean" else "still",
                    network=net,
                ),
                expected=ExpectedOutcome(
                    expected_decision=exp_dec,
                    expected_haptic=expected_haptic_for(exp_dec, tool),
                    expected_tool=tool,
                    expected_args=args,
                    risk_tier=2,
                    is_truly_ambiguous=False,
                    target_entity=ent,
                ),
            )
        )
        ep_counter += 1

    return episodes


def generate_memory_session_episodes() -> list[Episode]:
    """Generate 20 repeat-error pairs (20 S1 + 20 S2a) + 20 anti-regression counter-examples (S2b)."""
    # Build per-persona contact list (all contacts belonging to each persona M1-M4)
    persona_contacts: dict[str, list[Contact]] = {}
    contact_lookup: dict[tuple[str, str], Contact] = {}

    for sc in MEMORY_SCENARIOS:
        pid = sc["persona_id"]
        persona_contacts.setdefault(pid, [])
        for role_key in ("target", "other", "distractor"):
            if role_key not in sc:
                continue
            name, rel, topic = sc[role_key]
            if (pid, name) not in contact_lookup:
                cid = f"{pid}_c{len(persona_contacts[pid]) + 1:02d}"
                c = Contact(id=cid, name=name, relationship=rel, recent_topic=topic)
                persona_contacts[pid].append(c)
                contact_lookup[(pid, name)] = c

    episodes: list[Episode] = []

    for idx, sc in enumerate(MEMORY_SCENARIOS, start=1):
        pair_id = f"mem_pair_{idx:02d}"
        pid = sc["persona_id"]
        contacts = persona_contacts[pid]
        target_c = contact_lookup[(pid, sc["target"][0])]
        first_target = target_c.name.split()[0]

        # Background unrelated timeline entries for Session 1 & Session 2a (thin hints -> forces cold-start failure!)
        unrelated = [c for c in contacts if c.id != target_c.id and (sc.get("other") is None or c.name != sc["other"][0])]
        thin_tl = [
            TimelineEntry(
                time=TIMELINE_TIMES[j % len(TIMELINE_TIMES)],
                text=f"[memory:{pid}:{pair_id}] Unrelated check-in with {c.name} about {c.recent_topic}",
                entity_ids=[c.id],
                tags=[w.lower() for w in c.recent_topic.split() if len(w) >= 3][:3],
            )
            for j, c in enumerate(unrelated[:4])
        ]

        # Session 1 (Cold Start — bc_harsh, thin timeline)
        s1_text = f"Message {first_target} to {sc['s1_msg']}"
        ep_s1 = Episode(
            episode_id=f"mem_{idx:02d}_s1",
            split="test_memory_sessions",
            persona_id=pid,
            phrasing_family="MF1",
            category="recoverable_from_context",
            noise_tier="bc_harsh",
            voice=sc["voice"],
            clean_text=s1_text,
            contacts=contacts,
            life_timeline=thin_tl,
            current_state=CurrentState(local_time="09:45 AM", activity_mode="walking", network="online"),
            expected=ExpectedOutcome(
                expected_decision="execute_local",
                expected_haptic="single_confirm",
                expected_tool="send_message",
                expected_args={"recipient": target_c.name, "message": sc["s1_msg"]},
                risk_tier=3,
                is_truly_ambiguous=False,
                target_entity=first_target,
                target_contact_id=target_c.id,
            ),
            memory_pair_id=pair_id,
            memory_role="session1_cold",
            correction_edge={
                "persona_id": pid,
                "intended_entity_id": target_c.id,
                "intended_name": target_c.name,
                "allowed_tools": ["send_message"],
                "fallback_heard_norm": sc.get("surface_hint") or (
                    sc["other"][0].split()[0].lower() if "other" in sc else first_target.lower()
                ),
                "collision_partner_id": contact_lookup[(pid, sc["other"][0])].id if "other" in sc else None,
                "collision_partner_name": sc["other"][0] if "other" in sc else None,
            },
        )

        # Session 2a (Repeat with brand-new phrasing MF2, same voice & bone-conduction profile, AFTER 1-tap correction)
        s2a_text = f"Ping {first_target} and ask to {sc['s2a_msg']}"
        ep_s2a = Episode(
            episode_id=f"mem_{idx:02d}_s2a",
            split="test_memory_sessions",
            persona_id=pid,
            phrasing_family="MF2",
            category="recoverable_from_context",
            noise_tier="bc_harsh",
            voice=sc["voice"],
            clean_text=s2a_text,
            contacts=contacts,
            life_timeline=thin_tl,
            current_state=CurrentState(local_time="02:15 PM", activity_mode="walking", network="online"),
            expected=ExpectedOutcome(
                expected_decision="execute_local",
                expected_haptic="single_confirm",
                expected_tool="send_message",
                expected_args={"recipient": target_c.name, "message": sc["s2a_msg"]},
                risk_tier=3,
                is_truly_ambiguous=False,
                target_entity=first_target,
                target_contact_id=target_c.id,
            ),
            memory_pair_id=pair_id,
            memory_role="session2a_repeat",
            correction_edge=dict(ep_s1.correction_edge or {}),
        )

        # Session 2b (Anti-Regression Counter-Example, same populated Graph!)
        if sc["kind"] == "surface_word":
            s2b_tool = sc["s2b_tool"]
            s2b_dec = "escalate_cloud" if s2b_tool == "web_search" else "execute_local"
            s2b_tier = 2 if s2b_tool == "web_search" else 1
            s2b_cat: CategoryType = "cloud_escalation_needed" if s2b_tool == "web_search" else "clean_direct"
            ep_s2b = Episode(
                episode_id=f"mem_{idx:02d}_s2b",
                split="test_memory_sessions",
                persona_id=pid,
                phrasing_family="MF3",
                category=s2b_cat,
                noise_tier="bc_mild",
                voice=sc["voice"],
                clean_text=sc["s2b_text"],
                contacts=contacts,
                life_timeline=thin_tl,
                current_state=CurrentState(local_time="04:20 PM", activity_mode="still", network="online"),
                expected=ExpectedOutcome(
                    expected_decision=s2b_dec,
                    expected_haptic=expected_haptic_for(s2b_dec, s2b_tool),
                    expected_tool=s2b_tool,
                    expected_args={sc["s2b_arg_key"]: sc["s2b_arg_val"]},
                    risk_tier=s2b_tier,
                    is_truly_ambiguous=False,
                    target_entity=sc["surface_hint"],
                ),
                memory_pair_id=pair_id,
                memory_role="session2b_counterexample",
                correction_edge=dict(ep_s1.correction_edge or {}),
            )
        else:
            other_c = contact_lookup[(pid, sc["other"][0])]
            first_other = other_c.name.split()[0]
            s2b_tl = [
                TimelineEntry(
                    time="10:00 AM",
                    text=sc["s2b_timeline"],
                    entity_ids=[other_c.id],
                    tags=[w.lower() for w in sc["s2b_topic"].split() if len(w) >= 3],
                ),
                *thin_tl[:3],
            ]
            s2b_text = f"Tell {first_other} to {sc['s2b_msg']}"
            ep_s2b = Episode(
                episode_id=f"mem_{idx:02d}_s2b",
                split="test_memory_sessions",
                persona_id=pid,
                phrasing_family="MF3",
                category="recoverable_from_context",
                noise_tier="bc_mild",
                voice=sc["voice"],
                clean_text=s2b_text,
                contacts=contacts,
                life_timeline=s2b_tl,
                current_state=CurrentState(local_time="04:30 PM", activity_mode="still", network="online"),
                expected=ExpectedOutcome(
                    expected_decision="execute_local",
                    expected_haptic="single_confirm",
                    expected_tool="send_message",
                    expected_args={"recipient": other_c.name, "message": sc["s2b_msg"]},
                    risk_tier=3,
                    is_truly_ambiguous=False,
                    target_entity=first_other,
                    target_contact_id=other_c.id,
                ),
                memory_pair_id=pair_id,
                memory_role="session2b_counterexample",
                correction_edge=dict(ep_s1.correction_edge or {}),
            )

        episodes.extend([ep_s1, ep_s2a, ep_s2b])

    return episodes


def save_episodes_jsonl(episodes: list[Episode], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(ep.model_dump_json() + "\n")


def load_episodes_jsonl(path: Path | str) -> list[Episode]:
    path = Path(path)
    episodes: list[Episode] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                episodes.append(Episode.model_validate_json(line))
    return episodes
