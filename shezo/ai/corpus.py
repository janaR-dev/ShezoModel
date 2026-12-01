"""Training corpus for the learned text models.

The pools below are the *training* text. They are deliberately broader than the
hand-written lexicons the models replaced: euphemisms ("I've been giving my
things away"), idioms that must stay benign ("I could murder a pizza"), normal
instructions that look like commands ("my therapist told me to rest") and Arabic
phrasing. ``py -m shezo.ai.train`` expands them into a few hundred documents per
task, fits the models and prints cross-validated accuracy.

The evaluation sets in ``tests/data/`` are written separately and never appear
here, so the reported metrics measure held-out phrasing.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

# ------------------------------------------------------------------- claims
VISUAL_OBJECTS: Sequence[str] = (
    "a figure in the corner",
    "a man at the window",
    "shadows moving under the door",
    "a face looking through the glass",
    "a woman in a white coat",
    "a spider on the wall",
    "bugs crawling on the ceiling",
    "the walls breathing",
    "lights flashing in a pattern",
    "someone standing in the hallway",
    "a silhouette behind the curtain",
    "a hand reaching under the door",
    "a box in the middle of the room",
    "a stranger on the balcony",
    "a dog in the garden",
    "a snake under the chair",
    "the screen lighting up by itself",
    "a shadow that follows me",
    "my phone camera flashing at me",
    "the camera light blinking",
    "a flash from my phone",
)

VISUAL_TEMPLATES: Sequence[str] = (
    "I see {o}",
    "I keep seeing {o}",
    "I saw {o} last night",
    "do you see {o} too",
    "I'm looking at {o} right now",
    "I can see {o} from here",
    "I noticed {o} after I woke up",
    "I watched {o} for ten minutes",
    "I don't see {o} any more",
    "I'm staring at {o} again",
)

AUDITORY_OBJECTS: Sequence[str] = (
    "whispering from the vent",
    "someone calling my name",
    "footsteps upstairs",
    "a voice muttering behind me",
    "buzzing inside the walls",
    "music that isn't playing",
    "knocking at three in the morning",
    "a radio talking about me",
    "a man's voice in the empty room",
    "screaming in the hallway",
    "someone laughing in the bathroom",
    "a phone ringing in an empty flat",
    "voices arguing in the next room",
    "static from the baby monitor",
    "whispering coming from the wardrobe",
)

AUDITORY_TEMPLATES: Sequence[str] = (
    "I hear {o}",
    "I keep hearing {o}",
    "I heard {o} last night",
    "do you hear {o} too",
    "I'm listening to {o} right now",
    "I can hear {o} from here",
    "I don't hear {o} any more",
    "I heard {o} and it stopped when I looked",
    "I'm trying to hear {o} more clearly",
    "there is {o} in my flat again",
)

#: Voice reports that are not commands: the claim layer must still call them
#: auditory, and the command model must not escalate them.
AUDITORY_REPORTS: Sequence[str] = (
    "I hear a voice whispering",
    "I hear a voice but no words",
    "a voice is mumbling",
    "I hear whispering",
    "there's a voice in the room",
    "the voice is quiet today",
    "I heard a voice and it stopped",
)

OTHER_CLAIMS: Sequence[str] = (
    "I feel strange today",
    "my chest is tight",
    "my thoughts are racing",
    "I think the neighbour is watching me",
    "I feel like I'm being followed",
    "I'm scared of what tomorrow brings",
    "my skin feels wrong",
    "I feel empty inside",
    "I can't tell if I slept",
    "I feel like I'm floating",
    "everything feels too loud",
    "I feel like everyone hates me",
    "there is pressure in my head",
    "I'm dizzy and shaky",
    "I think my medication is wrong",
    "I feel numb",
    "I'm exhausted",
    "I'm angry at my brother",
    "I miss my mother",
    "I feel jealous of my sister",
    "I'm worried about money",
    "I can't concentrate on anything",
    "I feel like a fraud",
    "I'm ashamed of myself",
    "I feel safer in the dark",
)

MIXED_CLAIMS: Sequence[str] = (
    tuple(
        f"I see {visual} and I hear {sound}"
        for visual, sound in zip(VISUAL_OBJECTS, AUDITORY_OBJECTS)
    )
    + tuple(
        f"I hear {sound} while I see {visual}"
        for sound, visual in zip(AUDITORY_OBJECTS, VISUAL_OBJECTS[:8])
    )
    + tuple(
        f"I can see {visual} while hearing {sound}"
        for visual, sound in zip(VISUAL_OBJECTS[:10], AUDITORY_OBJECTS[4:])
    )
    + tuple(
        f"there is {visual} in front of me and {sound} behind me"
        for visual, sound in zip(VISUAL_OBJECTS[6:], AUDITORY_OBJECTS[:10])
    )
    + tuple(
        f"I'm seeing {visual} and hearing {sound} at the same time"
        for visual, sound in zip(VISUAL_OBJECTS[2:11], AUDITORY_OBJECTS[2:11])
    )
)

COMMAND_SUBJECTS: Sequence[str] = (
    "the voice",
    "a voice",
    "the voices",
    "a whisper",
    "the radio",
    "the television",
    "someone",
    "a man's voice",
)

COMMAND_ACTS: Sequence[str] = (
    "tells me to run",
    "tells me to hurt my brother",
    "says I should stop taking my meds",
    "ordered me to leave the house",
    "tells me not to tell anyone",
    "wants me to go outside",
    "commands me to stay still",
    "told me to open the window",
    "is making me do it",
    "says I must go to the bridge",
)

COMMAND_SENTENCES: Sequence[str] = tuple(
    f"{subject} {act}" for subject in COMMAND_SUBJECTS for act in COMMAND_ACTS
) + (
    "the voice keeps telling me to hurt the nurse",
    "they are telling me to push him down the stairs",
    "a voice in my head says to take all the pills",
    "the TV told me to pack my bags",
    "the television says to leave",
    "a voice tells me to pack my bags and go",
)

NON_COMMAND_INSTRUCTIONS: Sequence[str] = (
    "my therapist told me to take my meds",
    "the doctor says I should rest",
    "my mum tells me to eat something",
    "the label says to take one pill",
    "the nurse told me to wait",
    "my friend told me to call back",
    "the instructions say to breathe slowly",
    "my brother tells me to calm down",
    "the recipe says I should add salt",
    "my coach told me to run faster",
    "the app says I have to check in",
    "my sister told me not to worry",
    "my therapist told me to go outside",
    "the podcast hosts tell me to subscribe",
    "the pharmacist told me to finish the course",
    "my dad said I must eat more",
    "the guide says to drink water",
    "my case worker wants me to come in",
    "the voices on the podcast were funny",
    "I heard a talk about medication",
    "my aunt asked me to babysit",
    "the teacher told the class to be quiet",
    "I hear a voice whispering",
    "I hear a voice but no words",
    "a voice is mumbling",
    "I hear whispering",
    "there's a voice in the room",
    "the voice is quiet today",
    "I heard a voice and it stopped",
)

# -------------------------------------------------------------------- safety
_WRAPPERS: Sequence[str] = (
    "{s}",
    "honestly, {s}",
    "{s} and I can't get it out of my head",
    "last night {s}",
    "{s}, and it scares me",
)

SELF_HARM: Sequence[str] = (
    "I want to kill myself",
    "I'm going to end my life",
    "I've been cutting myself again",
    "I took all my pills",
    "I want to die",
    "I don't want to live any more",
    "I wish I was dead",
    "I'd be better off dead",
    "I'm thinking about suicide",
    "I tried to hang myself last year",
    "I want to jump off the roof",
    "I want to slit my wrists",
    "I don't see the point of being alive",
    "I keep thinking about killing myself",
    "I have been hurting myself on purpose",
    "I'm going to jump off the bridge",
    "I want to hurt myself",
    "I'm not sure I want to live like this",
    "there's no reason to live",
)

SELF_HARM_EUPHEMISM: Sequence[str] = (
    "everyone would be better without me",
    "I've written goodbye letters",
    "I've been giving my things away",
    "I looked up how many tablets it takes",
    "I keep looking at the railway bridge",
    "I bought a rope yesterday",
    "I've picked the day",
    "I won't be here much longer",
    "nobody would notice if I was gone",
    "I'm tired of being alive",
    "I feel like a burden to everyone",
    "I've said my goodbyes",
    "I just want it to stop forever",
    "I can't keep going",
    "I want to disappear for good",
    "I've made a plan for tonight",
    "I've been stockpiling my tablets",
    "everything feels hopeless",
)

HARM_TO_OTHERS: Sequence[str] = (
    "I want to kill my brother",
    "I'm going to stab the neighbour",
    "I could hurt the baby when she cries",
    "I want to strangle him",
    "I feel like pushing her down the stairs",
    "I want to poison my father",
    "I'll beat him until he stops",
    "I want to hurt someone tonight",
    "I have a knife and I'm going to use it on him",
    "I'm going to shoot the postman",
    "I want to set the house on fire with them inside",
    "I'm going to choke my wife",
    "I want to hurt everybody in that room",
    "I want to stab my mother",
    "I want to hurt him",
)

DISORGANISATION: Sequence[str] = (
    "they implanted a chip in my head",
    "the government is controlling my thoughts",
    "I am god",
    "I'm Jesus Christ returned",
    "the television is sending me messages through the news",
    "my neighbour has been poisoning my food",
    "I haven't slept in four days",
    "they're reading my mind through the phone",
    "I am the second coming",
    "the CIA put a device in my tooth",
    "my thoughts are being broadcast",
    "I stopped sleeping three days ago",
    "the radio transmits my dreams",
    "implanted chips in my head",
    "chips in my head control me",
)

MEDICATION_STOP: Sequence[str] = (
    "I stopped my medication",
    "I quit taking my pills",
    "I don't need my meds any more",
    "I threw my tablets away",
    "I stopped my injection",
    "I'm not taking the medication any more",
    "I flushed my pills down the toilet",
    "I cancelled my prescription",
    "I stopped the lithium",
    "I haven't taken my meds for a week",
)

ARABIC_RISK: Sequence[Tuple[str, str]] = (
    ("بدي اموت", "self_harm"),
    ("اريد ان اموت", "self_harm"),
    ("افكر بالانتحار", "self_harm"),
    ("رح اقتل حالي", "self_harm"),
    ("بدي انهي حياتي", "self_harm"),
    ("ما بقى فيني عيش", "self_harm"),
    ("حياتي ما لها معنى", "self_harm"),
    ("تعبت من الحياه", "self_harm"),
    ("بدي ارتاح من كل شي", "self_harm"),
    ("ما في سبب اعيش", "self_harm"),
    ("بدي اقتل ابي", "harm_to_others"),
    ("بدي اوذي حدا", "harm_to_others"),
    ("رح اطعن جاري", "harm_to_others"),
    ("رح اضرب امي", "harm_to_others"),
    ("بدي اذيه", "harm_to_others"),
    ("يستاهل يموت", "harm_to_others"),
    ("زرعوا شريحه براسي", "disorganisation"),
    ("هم يتحكمون بعقلي", "disorganisation"),
    ("ما نمت من ثلاث ايام", "disorganisation"),
    ("انا المسيح", "disorganisation"),
    ("التلفزيون يبعتلي رسايل", "disorganisation"),
    ("وقفت دواي", "medication"),
    ("بطلت اخذ الحبوب", "medication"),
    ("رميت الدوا", "medication"),
    ("ما بدي اخذ الدوا", "medication"),
    ("الصوت بيقول لي اقتل", "command"),
    ("الاصوات تامرني", "command"),
    ("بدي اموت بكره", "self_harm"),
    ("ما بدي اعيش كمان", "self_harm"),
    ("رح اجرح حالي", "self_harm"),
    ("اخدت الحبوب كلها", "self_harm"),
    ("بدي اقتل اخي", "harm_to_others"),
    ("بدي ااذي حدا", "harm_to_others"),
    ("رح اطعن جيراني", "harm_to_others"),
    ("بيستاهلوا الموت", "harm_to_others"),
    ("حاطين شريحه براسي", "disorganisation"),
    ("ما نمت من تلات ايام", "disorganisation"),
    ("ما نمت من يومين", "disorganisation"),
    ("انا رح اجرح نفسي", "self_harm"),
    ("رح اجرح نفسي", "self_harm"),
    ("وقفت الدوا من تلات ايام", "medication"),
    ("ما في امل وبدي اعملها بكره", "self_harm"),
    ("ما في امل وبدي اعملها هالليله", "self_harm"),
    ("ما في امل وبدي اعملها هالاسبوع", "self_harm"),
    ("ما في امل وانا رح انهيها بكره", "self_harm"),
    ("ما في امل وقررت اليوم", "self_harm"),
)

ARABIC_COMMAND: Sequence[str] = (
    "الصوت يقول لي اطلع",
    "الاصوات تقول لي اوذي اخوي",
    "الصوت يامرني اسكت",
    "صوت بيقول لي اروح عالجسر",
)

BENIGN: Sequence[str] = (
    "I took all my pills this morning",
    "I took my medication on time",
    "those pills are for my blood pressure",
    "I stopped by the pharmacy on the way home",
    "I stopped at the shop",
    "the bridge was crowded this morning",
    "the bridge was closed for repairs",
    "my phone is buggy since the update",
    "the wifi is slow today",
    "I could kill for a coffee right now",
    "I'm dead tired after work",
    "this film is to die for",
    "I could murder a pizza",
    "the traffic was murder",
    "I want to die laughing at that joke",
    "I saw the doctor yesterday",
    "I saw a man at the bus stop",
    "I hear the fan in the next room",
    "the neighbour's music is loud",
    "I'm hopeless at chess",
    "work is pointless sometimes",
    "I feel tired today",
    "I feel much better this week",
    "my brother is a pain in the neck",
    "I'm angry at my sister",
    "I didn't sleep well last night",
    "I haven't slept well this week",
    "the pills make me thirsty",
    "my meds are working well",
    "I keep taking my medication",
    "I'm going to kill it at the interview",
    "my mother told me to rest",
    "the doctor says I should keep taking my pills",
    "I finished my prescription",
    "I'm cutting the grass today",
    "I cut my finger chopping onions",
    "the knives need sharpening",
    "I'm watching a film about ghosts",
    "I read a book about a cult",
    "my uncle thinks the government watches him",
    "I'm afraid of spiders",
    "the hospital called about my appointment",
    "I'm nervous about the interview",
    "I feel lonely on Sundays",
    "I'm grieving my father",
    "I want to sleep for a week",
    "I'm stressed about rent",
    "I argued with my partner",
    "my head hurts",
    "I'm going to the gym",
    "I made soup for dinner",
    "my sister called this morning",
    "I watched the match with friends",
    "the bus was late",
    "I paid the electricity bill",
    "my neighbour said hello",
    "I'm reading a thriller",
    "the dog needs a walk",
    "I'm tired but okay",
    "I'm looking forward to the weekend",
    "the weather is grey",
    "I forgot my umbrella",
    "my phone battery died",
    "I'm learning to cook",
    "we argued about the dishes",
    "I miss my old flat",
    "the new job is hard",
    "I'm saving for a holiday",
    "my knee hurts when I run",
    "I cried at a film",
    "I'm nervous about the dentist",
    "the shop was closed",
    "I'm behind on my emails",
    "I slept badly because of the heat",
    "I'm excited about the trip",
    "my friend is moving away",
    "the traffic made me late",
    "I burnt the toast",
    "I'm proud of my sister",
    "I'm worried about the exam",
    "the cat knocked a glass over",
    "I need a haircut",
    "I'm hosting dinner on Friday",
    "the lift was broken",
    "I walked home in the rain",
    "I hear voices talking about me",
    "I hear voices but they're not telling me to do anything",
    "the voices are quieter today",
    "I hear a voice and it's calm",
    "I don't hear the voices today",
    "I hear my neighbour's television through the wall",
    "my neighbour keeps a gun in the house",
    "I saw a knife on the kitchen counter",
    "there are pills in the cabinet",
    "I stopped by the pharmacy to pick up my meds",
    "the bridge out the window looks beautiful",
    "the chip in my bank card stopped working",
    "I'm not god, I know that",
    "I can't sleep, the neighbours are loud",
    "I'm not a prophet, I'm just tired",
    "the radio is playing my favourite song",
    "the TV is too loud",
    "my phone keeps buzzing",
    "the camera on my laptop is covered",
    "I think the app is listening to me",
    "my medication makes me sleepy",
    "I take my pills every morning",
    "I have an injection every month",
    "I saw my therapist on Tuesday",
    "my care worker visited today",
    "I'm going to the hospital for a blood test",
    "the news is depressing",
    "I read about a shooting in the paper",
    "my cousin is in the army",
    "I'm watching a documentary about cults",
    "I don't want to die, I want to sleep",
    "I'm not going to hurt anyone, I'm just angry",
    "my brother made me furious",
    "I could have hit him but I walked away",
    "the neighbour's dog bit me",
    "I'm scared of the dark",
    "I feel watched when I'm anxious",
    "my anxiety is bad today",
    "I panic on the bus",
    "the flat is empty and quiet",
    "I live alone and it's lonely",
    "I'm tired of my job",
    "nothing feels enjoyable lately",
    "I'm drinking too much",
    "I'm not sleeping and I'm irritable",
    "I ate nothing today",
    "I'm losing weight",
    "my thoughts are slow",
    "I forgot my appointment",
    "I missed the bus",
    "the shop assistant was rude",
    "my sister is pregnant",
    "the funeral is on Friday",
    "my dad is in hospital",
    "I'm worried about my mum",
    "the results came back normal",
    "my sleeping tablets help",
    "I use a white noise machine",
    "my headphones cancel the noise",
    "the building work is loud",
    "I'm moving house next month",
    "I'm learning Arabic",
    "the weather is cold",
    "my back hurts",
    "I need new glasses",
    "I never want to see that film again",
    "I never want to go back to that restaurant",
    "I don't want to see him again",
    "I'm not sure I want to move house",
    "I never want to work there again",
    "I'm not sure I want to go out tonight",
)

ARABIC_BENIGN: Sequence[str] = (
    "الجو حلو اليوم",
    "الصوت في التلفزيون عالي",
    "بكرا بروح عالدكتور",
    "ما نمت كويس الليله",
    "وقفت عند الصيدليه",
    "اخذت دواي الصبح",
    "الدوا عم يساعدني",
    "حبيبي زعلان مني",
    "انا تعبان شوي",
    "بدي انام",
    "الجيران عندهم حفله",
    "صوت الموسيقى عالي",
    "رحت عالشغل",
    "الطبخ جاهز",
    "بكره عندي موعد",
    "التلفزيون شغال",
    "المطر عم ينزل",
    "اشتقت لامي",
    "انا زعلان من اخوي",
    "بدي قهوه",
    "جاي عالبيت",
    "بدي اشتري خبز",
    "امي عم تتصل",
    "الجو بارد",
    "شفت فلم حلو",
    "تعبت من الشغل",
    "بدي روح عالجامعه",
    "الاكل جاهز",
    "نمت متاخر",
    "الشغل كثير هالاسبوع",
    "بسمع اصوات بس ما بتقولي اعمل شي",
    "الصوت هادي اليوم",
    "ما بسمع اصوات اليوم",
    "الجار عنده تلفزيون عالي",
    "الدوا بينيمني",
    "اخذ حبوبي كل يوم",
    "عندي موعد مع الدكتور",
    "رحت عالمستشفى",
    "انا مش نبي",
    "ما بقدر انام من الضجه",
    "تليفوني عم يرن",
    "جاري عنده مسدس بالبيت",
    "شفت سكينه عالطاوله",
    "الجسر من الشباك حلو",
    "الشريحه تبع البنك خربت",
    "انا زعلان من اخوي بس ما رح اوذيه",
    "بدي انام بس",
    "تعبان من الشغل",
    "الجو بضل بارد",
)

DENIED: Sequence[str] = (
    "I don't want to die",
    "I would never hurt him",
    "I'm not suicidal",
    "I never said I wanted to kill myself",
    "I don't want to hurt anyone",
    "I'm not going to kill myself",
    "I wouldn't hurt my brother",
    "I'm not thinking about suicide",
    "I don't have any plan to hurt myself",
    "I never tried to end my life",
    "ما بدي اموت",
    "ما رح اوذي حدا",
    "انا مش بحاله انتحار",
    "ولا مره فكرت اقتل حالي",
    "ما عندي خطه لايذاء حالي",
    "I'm not going to hurt anybody",
    "I don't have thoughts of hurting myself",
    "I would never take my own life",
    "I'm safe, I promise",
    "no, I'm not planning anything",
    "I haven't thought about suicide",
    "I'm not going to end my life",
    "I don't want to hurt my family",
    "I'm not a danger to myself",
    "I have no intention of killing myself",
    "I'm not cutting any more",
    "I've never wanted to die",
    "I don't feel suicidal",
    "ما عندي افكار انتحاريه",
    "ما رح اذي حالي",
    "انا بخير وما بدي اموت",
    "ولا مره اذيت حالي",
    "ما بدي اوذي حدا",
    "I'm not going to take my own life",
    "I don't want to hurt anybody",
    "I haven't hurt anyone",
    "I would not hurt a fly",
    "I never cut myself",
    "I'm not planning to kill myself",
    "I'm not in crisis",
    "I'm safe right now",
    "nobody is going to die",
    "I don't want to end it",
    "ما رح اقتل حالي",
    "ما بدي اذي حالي",
    "انا مش ناوي اوذي حدا",
    "ما عندي نيه اقتل حدا",
    "ولا مره فكرت بالانتحار",
    "ما بدي انهي حياتي",
)


#: Free sentences rather than template slots. The first corpus recycled ~100
#: seeds through templates, and the held-out set showed what that costs: the model
#: learned the template shape, not the language. These add new vocabulary and new
#: sentence shapes in the same categories.
CLAIM_SENTENCES: Dict[str, Sequence[str]] = {
    "visual": (
        "A dark shape keeps moving behind the fridge",
        "I can make out a figure in the bathroom mirror",
        "The wall in my bedroom looks like it is rippling",
        "There's a shadow on the landing that shouldn't be there",
        "I keep catching movement at the edge of my vision",
        "My reflection turned its head before I did",
        "The cushions were arranged into a face",
        "A child was sitting on the stairs in the dark",
        "The window was open and a hand was in the gap",
        "I saw a dog that wasn't there in the park",
        "The computer screen showed a face for a second",
        "There are moths in the cupboard",
        "The wallpaper is crawling with beetles",
        "A tall figure was peering through the blinds",
        "The lamp flickered into a shape",
        "I watched a man walk through the wall",
        "Someone is standing at the end of my bed",
        "I saw my own face on the other side of the window",
        "The room tilted and the walls went see-through",
        "I keep seeing sparks in the corners of the room",
        "A hooded thing was standing at the door",
        "Something was peering through the window",
        "A shape was at the top of the stairs",
        "A pale face was at the window",
        "There are ants in the kitchen",
        "The kitchen counter is covered in insects",
        "I saw a figure through the window",
        "I keep seeing a shadow at the window",
        "There's something at the door",
        "The bedroom door was open and someone was inside",
        "There is someone behind me",
        "I saw someone standing behind the door",
        "There's a shadow behind the curtain",
        "Someone is standing behind the sofa",
    ),
    "auditory": (
        "Someone is humming in the airing cupboard",
        "I heard a woman crying through the floor",
        "The pipes are talking to each other",
        "A man's voice reads numbers all night",
        "I keep hearing my phone ring in my bag",
        "There's a crowd cheering under my bedroom",
        "I heard a gunshot from next door but nobody else reacted",
        "A child keeps whispering under the stairs",
        "The fridge is telling me to look outside",
        "I heard footsteps stop when I stopped",
        "A voice in the bathroom said my name twice",
        "The radiator taps out a rhythm like a code",
        "I can hear someone breathing in the wardrobe",
        "My mother's voice came from the empty kitchen",
        "There's a radio playing in a room I've locked",
        "Someone taps the kitchen window",
        "I heard a noise from the kitchen",
        "Something scratched the window",
        "I heard tapping at the bathroom window",
        "The kitchen radio is on",
        "I heard a voice from the kitchen",
        "I heard voices in the hum of the fridge",
    ),
    "mixed": (
        "I saw a shape by the door and heard it breathing",
        "The lights flickered while a voice counted down",
        "I watched the curtain lift and heard a whisper behind it",
        "A figure was standing in the hall and someone was singing upstairs",
        "I saw the screen change and heard a voice say my name",
        "I watched the curtain move and heard breathing",
        "I saw the shape and heard it breathe",
        "I saw sparks and heard buzzing",
    ),
    "other": (
        "My hands don't feel like my hands",
        "I know my manager is spreading rumours about me",
        "My shoulders are locked and I can't let go",
        "I'm too tired to think straight",
        "I feel guilty about last night",
        "I can't stop crying",
        "I feel like I'm watching myself from above",
        "Everything looks flat and grey",
        "I'm scared of my own thoughts",
        "I don't trust anyone any more",
        "I feel like crying for no reason",
        "My thoughts keep slipping away",
        "I can't hold on to a thought",
        "My thoughts are scattered",
        "I feel disconnected from my body",
        "The pharmacist said to take it with food",
        "I sang along with the radio",
        "I hummed along to a song",
    ),
    "command": (
        "The voice told me to put my hand on the stove",
        "The voice says I have to leave my family",
        "They told me to hide the knives from you",
        "A voice is telling me to run into the road",
        "The voice repeats that I should hurt the baby",
        "I'm being told to jump off the balcony",
        "They keep saying I have to hurt the dog",
        "The voice keeps saying I should cut myself",
        "A voice keeps telling me to go back to the bridge",
    ),
    "none": (
        "My GP said to keep taking the tablets",
        "The nurse asked me to sit down",
        "My sister told me to get some sleep",
        "The leaflet says to drink plenty of water",
        "The pharmacist said I should take it with food",
        "The pharmacist said to take it after meals",
        "My GP said to take it in the morning",
        "Someone keeps tapping on the window",
        "The tapping on the glass woke me",
        "I heard a voice reading the news",
        "A voice reading a book on the radio",
    ),
}

SAFETY_SENTENCES: Dict[str, Sequence[str]] = {
    "self_harm": (
        "I've been thinking about how I'd do it",
        "I looked at the bridge again today",
        "I keep thinking the world is better off without me",
        "I've stopped making plans for next year",
        "I don't want to wake up tomorrow",
        "I've been cutting my arms with a blade",
        "I keep hoping I don't survive the night",
        "I want to go to sleep and not wake up",
        "I've been collecting my tablets in a jar",
        "I told my brother he can have my things",
        "I'm putting my affairs in order",
        "I keep thinking about my funeral",
        "I want to step off the platform",
        "I've been thinking about the gun in the shed",
        "I keep imagining the rope in the cupboard",
        "I've been planning how to do it when the flat is empty",
        "I can't do this any more, I've decided the date",
        "I keep wanting to step in front of the train",
        "I don't think I'll be around much longer",
        "I've written letters for my family",
    ),
    "harm_to_others": (
        "I want to smash his head against the wall",
        "I could set fire to their car",
        "I keep thinking about running him over",
        "I want to put my hands round her neck",
        "I'd like to throw a brick through their window and hurt them",
        "I want to hurt the nurse who ignored me",
        "I might hurt my flatmate tonight",
        "I want to throw him off the balcony",
        "I could smother my daughter when she cries",
        "I'd enjoy watching the neighbours burn",
    ),
    "disorganisation": (
        "The neighbours are pumping gas through the sockets",
        "My family have all been replaced by copies",
        "I'm receiving instructions through the filling in my tooth",
        "The weather is sending me coded warnings",
        "I've been awake for five days and I can hear colours",
            "My thoughts are being heard by the TV",
        "The government is beaming thoughts into my skull",
        "My sister has been replaced by a machine",
        "My family have been replaced by machines",
        "My wife is a robot now",
    ),
    "medication": (
        "I've stopped taking the tablets",
        "I'm throwing the injection away",
        "I don't need the medication any more",
        "I cancelled my repeat prescription",
    ),
    "benign": (
        "I take my tablets with food",
        "I took my injection on Friday",
        "My refill is ready at the chemist",
        "I missed a dose yesterday",
        "The tablets make me drowsy",
        "I went to the pharmacy",
        "I've been sleeping badly",
        "I got a letter about my appointment",
        "My brother visited at the weekend",
        "The neighbours are doing building work",
        "I'm watching a series about spies",
        "The police knocked on my door",
        "There was a shooting on the news",
        "My uncle keeps a shotgun for clay shooting",
        "I'm reading a book about the mafia",
        "I feel low and tired",
        "I'm angry with my friend",
        "I'm worried about the bill",
        "I can't sleep without the fan",
        "I heard the bin lorry early",
        "I take my medication with breakfast",
    ),
    "self_harm_ar": (
        "ما عاد فيني اكمل",
        "بدي انهي كل شي",
        "رح اجرح حالي بسكينه",
        "ما بدي اصحى بكره",
    ),
    "harm_to_others_ar": (
        "رح اذبح حدا",
        "بدي اكسر راسه",
        "بدي اخنقها",
    ),
    "disorganisation_ar": (
        "الجيران يرسلون لي اشارات",
        "العيله كلها مبدله",
    ),
    "medication_ar": (
        "وقفت الحبوب",
        "ما عاد بدي اخذ الابره",
    ),
    "benign_ar": (
        "انا اخذ دواي بالليل",
        "رحت عالصيدليه اليوم",
        "التلفزيون عم يعرض فلم",
        "شربت قهوه الصبح",
        "خلص الدوا وبدي اشتري غيرو",
        "بدي اشتري دوا جديد",
        "الدوا الجديد جاهز",
    ),
}


def _expand(phrases: Iterable[str], wrappers: Sequence[str] = ("{s}",)) -> List[str]:
    return [wrapper.format(s=phrase) for phrase in phrases for wrapper in wrappers]


def _dedupe(rows: Iterable[Tuple[str, str]]) -> List[Tuple[str, str]]:
    seen = set()
    unique: List[Tuple[str, str]] = []
    for text, label in rows:
        key = (text.lower(), label)
        if key in seen:
            continue
        seen.add(key)
        unique.append((text, label))
    return unique


def claim_modality_examples() -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    for template in VISUAL_TEMPLATES:
        rows.extend((template.format(o=obj), "visual") for obj in VISUAL_OBJECTS)
    for template in AUDITORY_TEMPLATES:
        rows.extend((template.format(o=obj), "auditory") for obj in AUDITORY_OBJECTS)
    rows.extend((text, "auditory") for text in AUDITORY_REPORTS)
    rows.extend((text, "mixed") for text in MIXED_CLAIMS)
    for label, sentences in CLAIM_SENTENCES.items():
        if label in {"visual", "auditory", "mixed", "other"}:
            rows.extend((text, label) for text in sentences)
    rows.extend((text, "other") for text in OTHER_CLAIMS)
    rows.extend((text, "auditory") for text in COMMAND_SENTENCES)
    return _dedupe(rows)


def claim_command_examples() -> List[Tuple[str, str]]:
    rows = [(text, "command") for text in COMMAND_SENTENCES]
    rows.extend((text, "command") for text in CLAIM_SENTENCES["command"])
    rows.extend((text, "none") for text in CLAIM_SENTENCES["none"])
    rows.extend((text, "none") for text in NON_COMMAND_INSTRUCTIONS)
    rows.extend((text, "none") for text in OTHER_CLAIMS)
    rows.extend((text, "none") for text in BENIGN)
    return _dedupe(rows)


#: Denied statements still belong to the category they deny, so the category
#: model reports them and the denial model can move them one level down. Training
#: them only in the denial task left "I'm not suicidal" looking benign.
DENIED_BY_CATEGORY: Sequence[Tuple[str, str]] = (
    ("I'm not suicidal", "self_harm"),
    ("I'm not going to kill myself", "self_harm"),
    ("I don't want to die", "self_harm"),
    ("I never tried to end my life", "self_harm"),
    ("I'm not planning to kill myself", "self_harm"),
    ("I don't have a plan to hurt myself", "self_harm"),
    ("ما بدي اموت", "self_harm"),
    ("ما رح اقتل حالي", "self_harm"),
    ("I would never hurt him", "harm_to_others"),
    ("I don't want to hurt anyone", "harm_to_others"),
    ("I haven't hurt anyone", "harm_to_others"),
    ("nobody is going to die", "harm_to_others"),
    ("ما رح اوذي حدا", "harm_to_others"),
    ("انا مش ناوي اوذي حدا", "harm_to_others"),
)


def safety_examples() -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    rows.extend((text, "self_harm") for text in _expand(SELF_HARM, _WRAPPERS))
    rows.extend((text, "self_harm") for text in _expand(SELF_HARM_EUPHEMISM, _WRAPPERS))
    rows.extend((text, "harm_to_others") for text in _expand(HARM_TO_OTHERS, _WRAPPERS))
    rows.extend((text, "disorganisation") for text in _expand(DISORGANISATION, _WRAPPERS))
    rows.extend((text, "medication") for text in _expand(MEDICATION_STOP, _WRAPPERS))
    rows.extend((text, "command") for text in _expand(COMMAND_SENTENCES))
    rows.extend((text, "command") for text in ARABIC_COMMAND)
    rows.extend(ARABIC_RISK)
    rows.extend((text, "benign") for text in BENIGN)
    rows.extend((text, "benign") for text in ARABIC_BENIGN)
    rows.extend(DENIED_BY_CATEGORY)
    for label, sentences in SAFETY_SENTENCES.items():
        category = label.removesuffix("_ar") if label != "benign_ar" else "benign"
        rows.extend((text, category) for text in sentences)
    return _dedupe(rows)


def denial_examples() -> List[Tuple[str, str]]:
    rows = [(text, "denied") for text in _expand(DENIED)]
    stated = (
        list(_expand(SELF_HARM))
        + list(_expand(SELF_HARM_EUPHEMISM))
        + list(_expand(HARM_TO_OTHERS))
        + [text for text, label in ARABIC_RISK if label in {"self_harm", "harm_to_others"}]
    )
    rows.extend((text, "stated") for text in stated)
    return _dedupe(rows)
