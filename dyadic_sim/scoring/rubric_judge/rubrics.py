"""Published questionnaire items and scoring anchors; see RUBRIC_JUDGE.md."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RubricItem:
    """One questionnaire item with its scoring anchors."""

    key: str
    """Stable identifier used in outputs, e.g. ``"reported_sadness"``."""

    number: int
    """Item number in the published instrument (1-based)."""

    name: str
    """Display name of the item."""

    definition: str
    """What the item rates, as the instrument describes it."""

    anchors: Mapping[int, str]
    """Published anchor text, keyed by the score it defines."""

    observer_rated: bool = False
    """Requires observation rather than transcript evidence."""

    def allowed_scores(self, score_range: tuple[int, int]) -> tuple[int, ...]:
        low, high = score_range
        return tuple(range(low, high + 1))


@dataclass(frozen=True)
class RubricInstrument:
    """A questionnaire: its items, score range, rating window and provenance."""

    key: str
    name: str
    construct: str
    score_range: tuple[int, int]
    time_frame: str
    items: tuple[RubricItem, ...]
    source: str
    intermediate_scores: str | None = None
    """How to use scale points that have no anchor of their own, if any."""

    total_range: tuple[int, int] = field(init=False)

    def __post_init__(self) -> None:
        low, high = self.score_range
        object.__setattr__(self, "total_range", (low * len(self.items), high * len(self.items)))
        keys = [item.key for item in self.items]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{self.name}: duplicate item keys")
        for item in self.items:
            bad = [s for s in item.anchors if not low <= s <= high]
            if bad:
                raise ValueError(f"{self.name}/{item.key}: anchors outside range: {bad}")
            if low not in item.anchors:
                raise ValueError(f"{self.name}/{item.key}: no anchor for the minimum score")

    def item(self, key: str) -> RubricItem:
        for item in self.items:
            if item.key == key:
                return item
        raise KeyError(f"{self.name} has no item {key!r}")

    def describe(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "construct": self.construct,
            "score_range": list(self.score_range),
            "total_range": list(self.total_range),
            "time_frame": self.time_frame,
            "items": [item.key for item in self.items],
            "source": self.source,
        }
# MADRS (Montgomery & Åsberg, 1979)

MADRS_RUBRIC = RubricInstrument(
    key="madrs",
    name="MADRS",
    construct="depression severity",
    score_range=(0, 6),
    time_frame="the patient's current state (recent days), as described in the session",
    source="Montgomery & Åsberg (1979), Br J Psychiatry 134:382-389",
    intermediate_scores=(
        "Anchors are defined for 0, 2, 4 and 6. Use 1, 3 or 5 when the evidence "
        "falls between the two neighbouring anchors."
    ),
    items=(
        RubricItem(
            key="apparent_sadness",
            number=1,
            name="Apparent sadness",
            definition=(
                "Representing despondency, gloom and despair (more than just ordinary "
                "transient low spirits) reflected in speech, facial expression, and "
                "posture. Rate by depth and inability to brighten up."
            ),
            anchors={
                0: "No sadness.",
                2: "Looks dispirited but does brighten up without difficulty.",
                4: "Appears sad and unhappy most of the time.",
                6: "Looks miserable all the time. Extremely despondent.",
            },
            observer_rated=True,
        ),
        RubricItem(
            key="reported_sadness",
            number=2,
            name="Reported sadness",
            definition=(
                "Representing reports of depressed mood, regardless of whether it is "
                "reflected in appearance or not. Includes low spirits, despondency or "
                "the feeling of being beyond help and without hope. Rate according to "
                "intensity, duration and the extent to which the mood is reported to be "
                "influenced by events."
            ),
            anchors={
                0: "Occasional sadness in keeping with the circumstances.",
                2: "Sad or low but brightens up without difficulty.",
                4: (
                    "Pervasive feelings of sadness or gloominess. The mood is still "
                    "influenced by external circumstances."
                ),
                6: "Continuous or unvarying sadness, misery or despondency.",
            },
        ),
        RubricItem(
            key="inner_tension",
            number=3,
            name="Inner tension",
            definition=(
                "Representing feelings of ill-defined discomfort, edginess, inner "
                "turmoil, mental tension mounting to either panic, dread or anguish. "
                "Rate according to intensity, frequency, duration and the extent of "
                "reassurance called for."
            ),
            anchors={
                0: "Placid. Only fleeting inner tension.",
                2: "Occasional feelings of edginess and ill-defined discomfort.",
                4: (
                    "Continuous feelings of inner tension or intermittent panic which the "
                    "patient can only master with some difficulty."
                ),
                6: "Unrelenting dread or anguish. Overwhelming panic.",
            },
        ),
        RubricItem(
            key="reduced_sleep",
            number=4,
            name="Reduced sleep",
            definition=(
                "Representing the experience of reduced duration or depth of sleep "
                "compared to the subject's own normal pattern when well."
            ),
            anchors={
                0: "Sleeps as usual.",
                2: "Slight difficulty dropping off to sleep or slightly reduced, light or fitful sleep.",
                4: "Sleep reduced or broken by at least two hours.",
                6: "Less than two or three hours sleep.",
            },
        ),
        RubricItem(
            key="reduced_appetite",
            number=5,
            name="Reduced appetite",
            definition=(
                "Representing the feeling of a loss of appetite compared with when "
                "well. Rate by loss of desire for food or the need to force oneself "
                "to eat."
            ),
            anchors={
                0: "Normal or increased appetite.",
                2: "Slightly reduced appetite.",
                4: "No appetite. Food is tasteless.",
                6: "Needs persuasion to eat at all.",
            },
        ),
        RubricItem(
            key="concentration_difficulties",
            number=6,
            name="Concentration difficulties",
            definition=(
                "Representing difficulties in collecting one's thoughts mounting to "
                "incapacitating lack of concentration. Rate according to intensity, "
                "frequency, and degree of incapacity produced."
            ),
            anchors={
                0: "No difficulties in concentrating.",
                2: "Occasional difficulties in collecting one's thoughts.",
                4: (
                    "Difficulties in concentrating and sustaining thought which reduces "
                    "ability to read or hold a conversation."
                ),
                6: "Unable to read or converse without great difficulty.",
            },
        ),
        RubricItem(
            key="lassitude",
            number=7,
            name="Lassitude",
            definition=(
                "Representing a difficulty getting started or slowness initiating and "
                "performing everyday activities."
            ),
            anchors={
                0: "Hardly any difficulty in getting started. No sluggishness.",
                2: "Difficulties in starting activities.",
                4: "Difficulties in starting simple routine activities which are carried out with effort.",
                6: "Complete lassitude. Unable to do anything without help.",
            },
        ),
        RubricItem(
            key="inability_to_feel",
            number=8,
            name="Inability to feel",
            definition=(
                "Representing the subjective experience of reduced interest in the "
                "surroundings, or activities that normally give pleasure. The ability "
                "to react with adequate emotion to circumstances or people is reduced."
            ),
            anchors={
                0: "Normal interest in the surroundings and in other people.",
                2: "Reduced ability to enjoy usual interests.",
                4: "Loss of interest in the surroundings. Loss of feelings for friends and acquaintances.",
                6: (
                    "The experience of being emotionally paralysed, inability to feel "
                    "anger, grief or pleasure and a complete or even painful failure to "
                    "feel for close relatives and friends."
                ),
            },
        ),
        RubricItem(
            key="pessimistic_thoughts",
            number=9,
            name="Pessimistic thoughts",
            definition=(
                "Representing thoughts of guilt, inferiority, self-reproach, "
                "sinfulness, remorse and ruin."
            ),
            anchors={
                0: "No pessimistic thoughts.",
                2: "Fluctuating ideas of failure, self-reproach or self-depreciation.",
                4: (
                    "Persistent self-accusations, or definite but still rational ideas of "
                    "guilt or sin. Increasingly pessimistic about the future."
                ),
                6: (
                    "Delusions of ruin, remorse or unredeemable sin. Self-accusations "
                    "which are absurd and unshakable."
                ),
            },
        ),
        RubricItem(
            key="suicidal_thoughts",
            number=10,
            name="Suicidal thoughts",
            definition=(
                "Representing the feeling that life is not worth living, that a "
                "natural death would be welcome, suicidal thoughts, and preparations "
                "for suicide. Suicide attempts should not in themselves influence the "
                "rating."
            ),
            anchors={
                0: "Enjoys life or takes it as it comes.",
                2: "Weary of life. Only fleeting suicidal thoughts.",
                4: (
                    "Probably better off dead. Suicidal thoughts are common, and suicide "
                    "is considered as a possible solution, but without specific plans or "
                    "intention."
                ),
                6: "Explicit plans for suicide when there is an opportunity. Active preparations for suicide.",
            },
        ),
    ),
)
# GAD-7 (Spitzer et al., 2006)

_GAD7_ANCHORS = {
    0: "Not at all.",
    1: "Several days.",
    2: "More than half the days.",
    3: "Nearly every day.",
}


def _gad7_item(number: int, key: str, text: str) -> RubricItem:
    return RubricItem(
        key=key,
        number=number,
        name=text,
        definition=f"Over the last 2 weeks, how often has the patient been bothered by: {text.lower()}?",
        anchors=_GAD7_ANCHORS,
    )


GAD7_RUBRIC = RubricInstrument(
    key="gad7",
    name="GAD-7",
    construct="generalized anxiety symptom frequency",
    score_range=(0, 3),
    time_frame="the last 2 weeks",
    source="Spitzer, Kroenke, Williams & Löwe (2006), Arch Intern Med 166:1092-1097",
    items=(
        _gad7_item(1, "nervous_anxious_on_edge", "Feeling nervous, anxious, or on edge"),
        _gad7_item(2, "uncontrollable_worry", "Not being able to stop or control worrying"),
        _gad7_item(3, "worrying_too_much", "Worrying too much about different things"),
        _gad7_item(4, "trouble_relaxing", "Trouble relaxing"),
        _gad7_item(5, "restlessness", "Being so restless that it is hard to sit still"),
        _gad7_item(6, "irritability", "Becoming easily annoyed or irritable"),
        _gad7_item(7, "feeling_afraid", "Feeling afraid, as if something awful might happen"),
    ),
)
# OASIS (Norman et al., 2006)

OASIS_RUBRIC = RubricInstrument(
    key="oasis",
    name="OASIS",
    construct="anxiety severity and impairment",
    score_range=(0, 4),
    time_frame="the past week",
    source="Norman, Cissell, Means-Christensen & Stein (2006), Depress Anxiety 23:245-249",
    items=(
        RubricItem(
            key="anxiety_frequency",
            number=1,
            name="Frequency of anxiety",
            definition="In the past week, how often has the patient felt anxious?",
            anchors={
                0: "No anxiety in the past week.",
                1: "Infrequent anxiety. Felt anxious a few times.",
                2: "Occasional anxiety. Felt anxious as much of the time as not. It was hard to relax.",
                3: "Frequent anxiety. Felt anxious most of the time. It was very difficult to relax.",
                4: "Constant anxiety. Felt anxious all of the time and never really relaxed.",
            },
        ),
        RubricItem(
            key="anxiety_intensity",
            number=2,
            name="Intensity of anxiety",
            definition=(
                "In the past week, when the patient has felt anxious, how intense or "
                "severe was the anxiety?"
            ),
            anchors={
                0: "Little or none: anxiety was absent or barely noticeable.",
                1: (
                    "Mild: anxiety was at a low level. It was possible to relax when I "
                    "tried. Physical symptoms were only slightly uncomfortable."
                ),
                2: (
                    "Moderate: anxiety was distressing at times. It was hard to relax or "
                    "concentrate, but I could do it if I tried. Physical symptoms were "
                    "uncomfortable."
                ),
                3: (
                    "Severe: anxiety was intense much of the time. It was very difficult "
                    "to relax or focus on anything else. Physical symptoms were extremely "
                    "uncomfortable."
                ),
                4: (
                    "Extreme: anxiety was overwhelming. It was impossible to relax at all. "
                    "Physical symptoms were unbearable."
                ),
            },
        ),
        RubricItem(
            key="avoidance",
            number=3,
            name="Avoidance",
            definition=(
                "In the past week, how often did the patient avoid situations, places, "
                "objects, or activities because of anxiety or fear?"
            ),
            anchors={
                0: "None: I do not avoid places, situations, activities, or things because of fear.",
                1: (
                    "Infrequent: I avoid something once in a while, but will usually face "
                    "the situation or confront the object. My lifestyle is not affected."
                ),
                2: (
                    "Occasional: I have some fear of certain situations, places, or "
                    "objects, but it is still manageable. My lifestyle has only changed in "
                    "minor ways. I always or almost always avoid the things I fear when "
                    "I'm alone, but can handle them if someone comes with me."
                ),
                3: (
                    "Frequent: I have considerable fear and really try to avoid the things "
                    "that frighten me. I have made significant changes in my lifestyle to "
                    "avoid the object, situation, activity, or place."
                ),
                4: (
                    "All the time: avoiding objects, situations, activities, or places has "
                    "taken over my life. My lifestyle has been extensively affected and I "
                    "no longer do things that I used to enjoy."
                ),
            },
        ),
        RubricItem(
            key="work_school_home_interference",
            number=4,
            name="Interference with work, school or home",
            definition=(
                "In the past week, how much did anxiety interfere with the patient's "
                "ability to do the things they needed to do at work, at school, or at home?"
            ),
            anchors={
                0: "None: no interference at work/home/school from anxiety.",
                1: (
                    "Mild: my anxiety has caused some interference at work/home/school. "
                    "Things are more difficult, but everything that needs to be done is "
                    "still getting done."
                ),
                2: (
                    "Moderate: my anxiety definitely interferes with tasks. Most things "
                    "are still getting done, but few things are being done as well as in "
                    "the past."
                ),
                3: (
                    "Severe: my anxiety has really changed my ability to get things done. "
                    "Some tasks are still being done, but many things are not. My "
                    "performance has definitely suffered."
                ),
                4: (
                    "Extreme: my anxiety has become incapacitating. I am unable to complete "
                    "tasks and have had to leave school, have quit or been fired from my "
                    "job, or have been unable to complete tasks at home and have faced "
                    "consequences like bill collectors, eviction, etc."
                ),
            },
        ),
        RubricItem(
            key="social_interference",
            number=5,
            name="Interference with social life and relationships",
            definition=(
                "In the past week, how much has anxiety interfered with the patient's "
                "social life and relationships?"
            ),
            anchors={
                0: "None: my anxiety doesn't affect my relationships.",
                1: (
                    "Mild: my anxiety slightly interferes with my relationships. Some of my "
                    "friendships and other relationships have suffered, but, overall, my "
                    "social life is still fulfilling."
                ),
                2: (
                    "Moderate: I have experienced some interference with my social life, "
                    "but I still have a few close relationships. I don't spend as much "
                    "time with others as in the past, but I still socialize sometimes."
                ),
                3: (
                    "Severe: my friendships and other relationships have suffered a lot "
                    "because of anxiety. I do not enjoy social activities. I socialize "
                    "very little."
                ),
                4: (
                    "Extreme: my anxiety has completely disrupted my social activities. "
                    "All of my relationships have suffered or ended. My family life is "
                    "extremely strained."
                ),
            },
        ),
    ),
)


RUBRICS: dict[str, RubricInstrument] = {
    rubric.key: rubric for rubric in (MADRS_RUBRIC, GAD7_RUBRIC, OASIS_RUBRIC)
}


def get_rubric(key: str) -> RubricInstrument:
    try:
        return RUBRICS[key]
    except KeyError:
        raise ValueError(
            f"Unknown rubric instrument {key!r}. Available: {', '.join(sorted(RUBRICS))}"
        ) from None
