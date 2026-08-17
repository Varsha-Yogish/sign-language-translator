import React, { useEffect, useRef, useState } from "react";
import {
  FilesetResolver,
  HandLandmarker,
} from "@mediapipe/tasks-vision";
import "./App.css";
import "./TrainingLab.css";

const asset = (file) => new URL(file, window.location.href).href;
const MODEL_URL = asset("models/hand_landmarker.task");

/* =========================================================
   GEOMETRY
========================================================= */

function distance(a, b) {
  if (!a || !b) return Infinity;

  return Math.sqrt(
    (a.x - b.x) ** 2 +
      (a.y - b.y) ** 2 +
      (a.z - b.z) ** 2
  );
}

function angle(a, b, c) {
  if (!a || !b || !c) return 0;

  const ab = {
    x: a.x - b.x,
    y: a.y - b.y,
    z: a.z - b.z,
  };

  const cb = {
    x: c.x - b.x,
    y: c.y - b.y,
    z: c.z - b.z,
  };

  const dot =
    ab.x * cb.x +
    ab.y * cb.y +
    ab.z * cb.z;

  const abMag = Math.sqrt(
    ab.x ** 2 +
      ab.y ** 2 +
      ab.z ** 2
  );

  const cbMag = Math.sqrt(
    cb.x ** 2 +
      cb.y ** 2 +
      cb.z ** 2
  );

  if (!abMag || !cbMag) return 0;

  const value = Math.max(
    -1,
    Math.min(1, dot / (abMag * cbMag))
  );

  return Math.acos(value) * (180 / Math.PI);
}

/* =========================================================
   FINGER DETECTION
========================================================= */

function fingerExtended(lm, mcp, pip, dip, tip) {
  if (!lm || lm.length !== 21) return false;

  const wrist = lm[0];

  return (
    distance(wrist, lm[tip]) >
      distance(wrist, lm[pip]) * 1.05 &&
    angle(
      lm[mcp],
      lm[pip],
      lm[dip]
    ) > 140 &&
    angle(
      lm[pip],
      lm[dip],
      lm[tip]
    ) > 135
  );
}

function getHandState(lm) {
  if (!lm || lm.length !== 21) {
    return {
      index: false,
      middle: false,
      ring: false,
      pinky: false,
      thumb: false,
      fist: false,
      open: false,
      peace: false,
      ok: false,
      rock: false,
      trust: false,
      pinch: false,
      point: false,
    };
  }

  const index = fingerExtended(
    lm,
    5,
    6,
    7,
    8
  );

  const middle = fingerExtended(
    lm,
    9,
    10,
    11,
    12
  );

  const ring = fingerExtended(
    lm,
    13,
    14,
    15,
    16
  );

  const pinky = fingerExtended(
    lm,
    17,
    18,
    19,
    20
  );

  const palmSize =
    distance(lm[0], lm[9]) || 0.1;

  /* -----------------------------------------
     THUMB
  ----------------------------------------- */

  const thumbAngle = angle(
    lm[2],
    lm[3],
    lm[4]
  );

  const thumb =
    distance(lm[4], lm[5]) >
      palmSize * 0.48 &&
    thumbAngle > 115;

  /* -----------------------------------------
     PINCH / OK
  ----------------------------------------- */

  const thumbIndexDistance =
    distance(lm[4], lm[8]);

  const pinch =
    thumbIndexDistance <
    palmSize * 0.72;

  const ok =
    thumbIndexDistance <
      palmSize * 0.48 &&
    middle &&
    ring &&
    pinky;

  /* -----------------------------------------
     BASIC STATES
  ----------------------------------------- */

  const open =
    index &&
    middle &&
    ring &&
    pinky;

  const fist =
    !index &&
    !middle &&
    !ring &&
    !pinky &&
    !thumb;

  const peace =
    index &&
    middle &&
    !ring &&
    !pinky;

  const rock =
    index &&
    !middle &&
    !ring &&
    pinky;

  const trust =
    index &&
    middle &&
    !ring &&
    !pinky &&
    thumbIndexDistance <
      palmSize * 0.95;

  const point =
    index &&
    !middle &&
    !ring &&
    !pinky;

  return {
    index,
    middle,
    ring,
    pinky,
    thumb,
    fist,
    open,
    peace,
    ok,
    rock,
    trust,
    pinch,
    point,
  };
}

/* =========================================================
   SINGLE HAND CLASSIFICATION
========================================================= */

function classifySingleHand(lm) {
  const s = getHandState(lm);

  if (!lm || lm.length !== 21) {
    return {
      name: "UNKNOWN",
      word: "",
      confidence: 0,
    };
  }

  /* =========================================
     COOL 🤘
     MUST BE BEFORE OTHER INDEX GESTURES
  ========================================= */

  if (
    s.index &&
    s.pinky &&
    !s.middle &&
    !s.ring
  ) {
    return {
      name: "COOL",
      word: "Cool",
      confidence: 96,
    };
  }

  /* =========================================
     BELIEF / TRUST 🤞
  ========================================= */

  if (
    s.index &&
    s.middle &&
    !s.ring &&
    !s.pinky
  ) {
    const indexMiddleClose =
      distance(lm[8], lm[12]) <
      distance(lm[8], lm[0]) * 0.50;

    if (indexMiddleClose) {
      return {
        name: "BELIEF / TRUST",
        word: "Belief Trust",
        confidence: 94,
      };
    }
  }

  /* =========================================
     OK 👌
  ========================================= */

  if (
    s.ok &&
    s.middle &&
    s.ring &&
    s.pinky
  ) {
    return {
      name: "OK",
      word: "Okay",
      confidence: 96,
    };
  }

  /* =========================================
     PEACE ✌️
  ========================================= */

  if (
    s.index &&
    s.middle &&
    !s.ring &&
    !s.pinky
  ) {
    return {
      name: "PEACE",
      word: "Peace",
      confidence: 95,
    };
  }

  /* =========================================
     THUMBS UP 👍
  ========================================= */

  if (
    s.thumb &&
    !s.index &&
    !s.middle &&
    !s.ring &&
    !s.pinky
  ) {
    return {
      name: "THUMBS UP",
      word: "Good",
      confidence: 95,
    };
  }

  /* =========================================
     HAD FOOD 🤌
  ========================================= */

  if (
    s.pinch &&
    !s.middle &&
    !s.ring &&
    !s.pinky
  ) {
    return {
      name: "HAD FOOD",
      word: "Had Food",
      confidence: 92,
    };
  }

  /* =========================================
     YOU 🫵
  ========================================= */

  if (s.point) {
    return {
      name: "YOU",
      word: "You",
      confidence: 91,
    };
  }

  /* =========================================
     FIST ✊
  ========================================= */

  if (s.fist) {
    return {
      name: "FIST",
      word: "Stop",
      confidence: 96,
    };
  }

  /* =========================================
     OPEN PALM 🖐️
  ========================================= */

  if (s.open) {
    return {
      name: "OPEN PALM",
      word: "Hello",
      confidence: 97,
    };
  }

  return {
    name: "UNKNOWN",
    word: "",
    confidence: 35,
  };
}

/* =========================================================
   TWO HAND HELPERS
========================================================= */

function palmDistance(hand1, hand2) {
  if (!hand1 || !hand2) return Infinity;

  return distance(
    hand1[0],
    hand2[0]
  );
}

function fingertipsDistance(hand1, hand2) {
  if (!hand1 || !hand2) {
    return {
      index: Infinity,
      thumb: Infinity,
      middle: Infinity,
      overall: Infinity,
    };
  }

  const index =
    distance(hand1[8], hand2[8]);

  const thumb =
    distance(hand1[4], hand2[4]);

  const middle =
    distance(hand1[12], hand2[12]);

  return {
    index,
    thumb,
    middle,
    overall:
      (index + thumb + middle) / 3,
  };
}

/* =========================================================
   🫶 I LOVE YOU DETECTION
========================================================= */

function detectLoveYou(hand1, hand2) {
  if (!hand1 || !hand2) return false;

  const a = getHandState(hand1);
  const b = getHandState(hand2);

  /*
   * Important:
   *
   * The previous detector required both index + thumb
   * on both hands. That was too strict.
   *
   * Here we allow several natural positions of the
   * two-hand heart gesture.
   */

  const tips =
    fingertipsDistance(
      hand1,
      hand2
    );

  const palms =
    palmDistance(
      hand1,
      hand2
    );

  const bothHaveIndex =
    a.index && b.index;

  const bothHaveThumb =
    a.thumb && b.thumb;

  const indexClose =
    tips.index < 0.34;

  const thumbClose =
    tips.thumb < 0.34;

  const palmsClose =
    palms < 0.55;

  /*
   * Strong heart shape:
   */

  if (
    bothHaveIndex &&
    bothHaveThumb &&
    indexClose &&
    thumbClose
  ) {
    return true;
  }

  /*
   * More tolerant heart shape.
   *
   * Useful when the camera is slightly far away
   * or the two hands are rotated.
   */

  if (
    bothHaveIndex &&
    bothHaveThumb &&
    palmsClose &&
    tips.overall < 0.38
  ) {
    return true;
  }

  /*
   * If thumbs/index fingers are near each other
   * but MediaPipe is slightly inconsistent with
   * one finger state.
   */

  if (
    palmsClose &&
    tips.index < 0.27 &&
    tips.thumb < 0.40
  ) {
    return true;
  }

  return false;
}

/* =========================================================
   🙏 THANK YOU
========================================================= */

function detectThankYou(hand1, hand2) {
  if (!hand1 || !hand2) return false;

  const palm =
    palmDistance(
      hand1,
      hand2
    );

  const index =
    distance(
      hand1[8],
      hand2[8]
    );

  const middle =
    distance(
      hand1[12],
      hand2[12]
    );

  return (
    palm < 0.34 &&
    index < 0.30 &&
    middle < 0.32
  );
}

/* =========================================================
   ✋👍 I AM FINE
========================================================= */

function detectIAmFine(hand1, hand2) {
  if (!hand1 || !hand2) return false;

  const a = getHandState(hand1);
  const b = getHandState(hand2);

  const aOpen =
    a.open;

  const bOpen =
    b.open;

  const aThumb =
    a.thumb &&
    !a.index &&
    !a.middle &&
    !a.ring &&
    !a.pinky;

  const bThumb =
    b.thumb &&
    !b.index &&
    !b.middle &&
    !b.ring &&
    !b.pinky;

  return (
    (aOpen && bThumb) ||
    (bOpen && aThumb)
  );
}

/* =========================================================
   👋👋 HOW ARE YOU?
========================================================= */

function detectHowAreYou(
  hand1,
  hand2,
  isWaving
) {
  if (!hand1 || !hand2) return false;

  const a = getHandState(hand1);
  const b = getHandState(hand2);

  /*
   * Primary condition:
   * both hands open + movement.
   */

  if (
    a.open &&
    b.open &&
    isWaving
  ) {
    return true;
  }

  return false;
}

/* =========================================================
   🙌 GOD BLESS
========================================================= */

function detectGodBless(hand1, hand2) {
  if (!hand1 || !hand2) return false;

  const a = getHandState(hand1);
  const b = getHandState(hand2);

  const bothOpen =
    a.open &&
    b.open;

  if (!bothOpen) return false;

  const averageY =
    (
      hand1[0].y +
      hand2[0].y
    ) / 2;

  /*
   * Raised hands.
   */

  return averageY < 0.48;
}

/* =========================================================
   👐 SORRY
========================================================= */

function detectSorry(hand1, hand2) {
  if (!hand1 || !hand2) return false;

  const a = getHandState(hand1);
  const b = getHandState(hand2);

  return (
    a.open &&
    b.open
  );
}

/* =========================================================
   TWO HAND CLASSIFICATION
========================================================= */

function classifyTwoHands(
  hand1,
  hand2,
  movementInfo
) {
  if (!hand1 || !hand2) {
    return null;
  }

  /*
   * IMPORTANT ORDER:
   *
   * I LOVE YOU
   * I AM FINE
   * HOW ARE YOU
   * GOD BLESS
   * THANK YOU
   * SORRY
   *
   * This prevents two-hand gestures from being
   * accidentally classified as simple single-hand
   * signs such as thumbs up.
   */

  if (
    detectLoveYou(
      hand1,
      hand2
    )
  ) {
    return {
      name: "I LOVE YOU",
      word: "I Love You",
      confidence: 98,
    };
  }

  if (
    detectIAmFine(
      hand1,
      hand2
    )
  ) {
    return {
      name: "I AM FINE",
      word: "I Am Fine",
      confidence: 98,
    };
  }

  if (
    detectHowAreYou(
      hand1,
      hand2,
      movementInfo?.isWaving
    )
  ) {
    return {
      name: "HOW ARE YOU?",
      word: "How Are You",
      confidence: 96,
    };
  }

  if (
    detectGodBless(
      hand1,
      hand2
    )
  ) {
    return {
      name: "GOD BLESS",
      word: "God Bless",
      confidence: 94,
    };
  }

  if (
    detectThankYou(
      hand1,
      hand2
    )
  ) {
    return {
      name: "THANK YOU",
      word: "Thank You",
      confidence: 94,
    };
  }

  if (
    detectSorry(
      hand1,
      hand2
    )
  ) {
    return {
      name: "SORRY",
      word: "Sorry",
      confidence: 93,
    };
  }

  return null;
}

/* =========================================================
   LANDMARK CONNECTIONS
========================================================= */

const CONNECTIONS = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],

  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],

  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],

  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],

  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],

  [0, 17],
];

/* =========================================================
   TEXT → SIGN DICTIONARY
========================================================= */

const signDictionary = {
  hello: {
    emoji: "👋",
    title: "HELLO",
    description: "Open palm waving gesture",
  },

  hi: {
    emoji: "👋",
    title: "HELLO",
    description: "Open palm waving gesture",
  },

  "i love you": {
    emoji: "🫶",
    title: "I LOVE YOU",
    description: "Two-hand heart gesture",
  },

  love: {
    emoji: "❤️",
    title: "LOVE",
    description: "Love / affection",
  },

  good: {
    emoji: "👍",
    title: "GOOD",
    description: "Thumbs up",
  },

  yes: {
    emoji: "👍",
    title: "YES",
    description: "Thumbs up",
  },

  no: {
    emoji: "❌",
    title: "NO",
    description: "Negative response",
  },

  okay: {
    emoji: "👌",
    title: "OKAY",
    description: "OK hand gesture",
  },

  ok: {
    emoji: "👌",
    title: "OKAY",
    description: "OK hand gesture",
  },

  peace: {
    emoji: "✌️",
    title: "PEACE",
    description: "Two-finger gesture",
  },

  stop: {
    emoji: "✋",
    title: "STOP",
    description: "Fist gesture",
  },

  "had food": {
    emoji: "🤌",
    title: "HAD FOOD",
    description: "Pinched fingers",
  },

  had: {
    emoji: "🤌",
    title: "HAD FOOD",
    description: "Pinched fingers",
  },

  food: {
    emoji: "🤌",
    title: "FOOD",
    description: "Food gesture",
  },

  "god bless": {
    emoji: "🙌",
    title: "GOD BLESS",
    description: "Two hands raised",
  },

  god: {
    emoji: "🙌",
    title: "GOD BLESS",
    description: "Two hands raised",
  },

  bless: {
    emoji: "🙌",
    title: "GOD BLESS",
    description: "Two hands raised",
  },

  "thank you": {
    emoji: "🙏",
    title: "THANK YOU",
    description: "Hands together",
  },

  thank: {
    emoji: "🙏",
    title: "THANK YOU",
    description: "Gratitude",
  },

  thanks: {
    emoji: "🙏",
    title: "THANK YOU",
    description: "Gratitude",
  },

  you: {
    emoji: "🫵",
    title: "YOU",
    description: "Pointing gesture",
  },

  "how are you": {
    emoji: "👋👋",
    title: "HOW ARE YOU?",
    description: "Two waving hands",
  },

  "i am fine": {
    emoji: "✋👍",
    title: "I AM FINE",
    description: "Open palm + thumbs up",
  },

  fine: {
    emoji: "✋👍",
    title: "I AM FINE",
    description: "Open palm + thumbs up",
  },

  sorry: {
    emoji: "👐",
    title: "SORRY",
    description: "Two-hand gesture",
  },

  "take care": {
    emoji: "❤️",
    title: "TAKE CARE",
    description: "Caring gesture",
  },

  "see you": {
    emoji: "👋",
    title: "SEE YOU",
    description: "Goodbye wave",
  },

  cool: {
    emoji: "🤘",
    title: "COOL",
    description: "Rock / cool gesture",
  },

  belief: {
    emoji: "🤞",
    title: "BELIEF / TRUST",
    description: "Crossed fingers",
  },

  trust: {
    emoji: "🤞",
    title: "BELIEF / TRUST",
    description: "Crossed fingers",
  },

  "belief trust": {
    emoji: "🤞",
    title: "BELIEF / TRUST",
    description: "Crossed fingers",
  },
};

/* =========================================================
   REALISTIC AI SIGN IMAGES
========================================================= */

const realisticSignImages = {
  "I LOVE YOU": asset("signs/i-love-you.png"),
  "HOW ARE YOU?": asset("signs/how-are-you.png"),
  "SORRY": asset("signs/sorry.png"),
  "HAD FOOD": asset("signs/had-food.png"),
  "GOD BLESS": asset("signs/god-bless.png"),
  "THANK YOU": asset("signs/thank-you.png"),
  "I AM FINE": asset("signs/i-am-fine.png"),
  "YOU": asset("signs/you.png"),
  "YES": asset("signs/yes.png"),
  "GOOD": asset("signs/yes.png"),
  "NO": asset("signs/no.png"),
  "HELLO": asset("signs/hello.png"),
  "STOP": asset("signs/stop.png"),
  "OKAY": asset("signs/okay.png"),
  "PEACE": asset("signs/peace.png"),
  "COOL": asset("signs/cool.png"),
  "BELIEF / TRUST": asset("signs/belief-trust.png"),
  "TAKE CARE": asset("signs/take-care.png"),
  "SEE YOU": asset("signs/see-you.png"),
  "PLEASE": asset("signs/please.png"),
  "HELP": asset("signs/help.png"),
};

function getRealisticSignImage(title) {
  return realisticSignImages[title] || "";
}


/* =========================================================
   NEXT-LEVEL HELPERS
========================================================= */

function confidenceLevel(value) {
  if (value >= 90) return { label: "HIGH", className: "high" };
  if (value >= 70) return { label: "MEDIUM", className: "medium" };
  return { label: "LOW", className: "low" };
}

function formatSentence(words) {
  if (!words || !words.length) return "";
  const text = words.join(" ").replace(/\s+/g, " ").trim();
  if (!text) return "";
  return text.charAt(0).toUpperCase() + text.slice(1) + (/[.!?]$/.test(text) ? "" : ".");
}

function getGuidance(handCount, currentGesture) {
  if (!handCount) return "Place your hand inside the camera frame.";
  if (handCount >= 2) {
    if (currentGesture === "Two Hands Detected") return "Both hands detected. Hold a supported two-hand sign steady.";
    if (currentGesture === "I LOVE YOU") return "Great! Keep the heart shape steady.";
    if (currentGesture === "I AM FINE") return "Keep the open palm and thumbs-up visible together.";
    if (currentGesture === "HOW ARE YOU?") return "Keep both open hands visible and wave naturally.";
    return "Two hands detected — hold the gesture steady for recognition.";
  }
  if (currentGesture === "UNKNOWN") return "Move your hand closer, keep fingers visible, and hold the sign steady.";
  return "Gesture detected. Hold it steady for accurate recognition.";
}

/* =========================================================
   APP
========================================================= */

export default function App() {
  const videoRef =
    useRef(null);

  const canvasRef =
    useRef(null);

  const handLandmarkerRef =
    useRef(null);

  const streamRef =
    useRef(null);

  const animationRef =
    useRef(null);

  const recognitionRef =
    useRef(null);

  const previousHandsRef =
    useRef([]);

  const waveFramesRef =
    useRef(0);

  const stableGestureRef =
    useRef("");

  const stableFramesRef =
    useRef(0);

  const lastAddedRef =
    useRef("");

  const lastAddedTimeRef =
    useRef(0);

  const autoSpeakRef = useRef(false);
  const lastAutoSpokenRef = useRef("");
  const sessionStartedRef = useRef(null);


  const [status, setStatus] =
    useState("Loading AI...");

  const [cameraRunning, setCameraRunning] =
    useState(false);

  const [handDetected, setHandDetected] =
    useState(false);

  const [landmarks, setLandmarks] =
    useState(0);

  const [gesture, setGesture] =
    useState("Waiting for hand...");

  const [confidence, setConfidence] =
    useState(0);

  const [sentence, setSentence] =
    useState([]);

  const [error, setError] =
    useState("");

  const [speechSupported, setSpeechSupported] =
    useState(false);

  const [listening, setListening] =
    useState(false);

  const [speechText, setSpeechText] =
    useState("");

  const [signSequence, setSignSequence] =
    useState([]);

  const [recognitionHistory, setRecognitionHistory] = useState([]);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [mirrorCamera, setMirrorCamera] = useState(true);
  const [recognitionPaused, setRecognitionPaused] = useState(false);
  const [sessionSeconds, setSessionSeconds] = useState(0);
  const [sessionDetected, setSessionDetected] = useState(0);
  const [sessionAccepted, setSessionAccepted] = useState(0);
  const [themeMode, setThemeMode] = useState("dark");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [showSplash, setShowSplash] = useState(true);
  const [autoSlideshow, setAutoSlideshow] = useState(true);
  const [slideshowSeconds, setSlideshowSeconds] = useState(2.5);
  const [activeDemo, setActiveDemo] = useState("");
  const [demoIndex, setDemoIndex] = useState(0);
  const [demoPlaying, setDemoPlaying] = useState(false);
  const [demoSpeed, setDemoSpeed] = useState(1800);
  const [speechLanguage, setSpeechLanguage] = useState("en-IN");
  const [cameraQuality, setCameraQuality] = useState("hd");
  const [confidenceThreshold, setConfidenceThreshold] = useState(60);
  const [autoClearSentence, setAutoClearSentence] = useState(false);
  const [compactMode, setCompactMode] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const demoTimerRef = useRef(null);

  /* =========================================================
     WHATSAPP-STYLE STARTUP SPLASH
     Shows automatically when the app opens.
  ========================================================= */
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setShowSplash(false);
    }, 2500);

    return () => window.clearTimeout(timer);
  }, []);


  /* =========================================================
     SESSION TIMER
  ========================================================= */

  useEffect(() => {
    if (!cameraRunning) return undefined;
    if (!sessionStartedRef.current) sessionStartedRef.current = Date.now();
    const timer = window.setInterval(() => {
      if (sessionStartedRef.current) {
        setSessionSeconds(Math.floor((Date.now() - sessionStartedRef.current) / 1000));
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [cameraRunning]);

  /* =========================================================
     INITIALIZATION
  ========================================================= */

  useEffect(() => {
    let cancelled = false;

    async function initializeAI() {
      try {
        setStatus("Loading AI...");
        setError("");

        const vision =
          await FilesetResolver.forVisionTasks(
            "./wasm"
          );

        const detector =
          await HandLandmarker.createFromOptions(
            vision,
            {
              baseOptions: {
                modelAssetPath:
                  MODEL_URL,
              },

              runningMode: "VIDEO",

              numHands: 2,

              minHandDetectionConfidence:
                0.40,

              minHandPresenceConfidence:
                0.40,

              minTrackingConfidence:
                0.40,
            }
          );

        if (cancelled) {
          detector.close();
          return;
        }

        handLandmarkerRef.current =
          detector;

        setStatus("AI READY");
      } catch (err) {
        console.error(
          "AI ERROR:",
          err
        );

        if (!cancelled) {
          setStatus("AI FAILED");

          setError(
            err?.message ||
              "Could not load MediaPipe AI."
          );
        }
      }
    }

    initializeAI();

    /* =====================================================
       SPEECH RECOGNITION
    ===================================================== */

    const SpeechRecognition =
      window.SpeechRecognition ||
      window.webkitSpeechRecognition;

    if (SpeechRecognition) {
      setSpeechSupported(true);

      const recognition =
        new SpeechRecognition();

      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = "en-IN";

      recognition.onstart = () => {
        setListening(true);
      };

      recognition.onend = () => {
        setListening(false);
      };

      recognition.onerror = (event) => {
        console.error(
          "Speech error:",
          event.error
        );

        setListening(false);

        if (
          event.error ===
          "not-allowed"
        ) {
          setError(
            "Microphone permission was denied."
          );
        }
      };

      recognition.onresult = (event) => {
        let finalText = "";
        let interimText = "";

        for (
          let i = event.resultIndex;
          i < event.results.length;
          i++
        ) {
          const transcript =
            event.results[i][0]
              .transcript;

          if (
            event.results[i].isFinal
          ) {
            finalText +=
              transcript + " ";
          } else {
            interimText += transcript;
          }
        }

        if (finalText) {
          setSpeechText(
            (previous) =>
              (
                previous +
                finalText
              ).trimStart()
          );
        } else if (interimText) {
          setSpeechText(
            (previous) =>
              previous +
              interimText
          );
        }
      };

      recognitionRef.current =
        recognition;
    }

    return () => {
      cancelled = true;

      if (animationRef.current) {
        cancelAnimationFrame(
          animationRef.current
        );
      }

      if (streamRef.current) {
        streamRef.current
          .getTracks()
          .forEach((track) =>
            track.stop()
          );
      }

      if (
        handLandmarkerRef.current
      ) {
        try {
          handLandmarkerRef.current.close();
        } catch {}
      }

      if (
        recognitionRef.current
      ) {
        try {
          recognitionRef.current.stop();
        } catch {}
      }
    };
  }, []);

  /* =========================================================
     START CAMERA
  ========================================================= */

  async function startCamera() {
    try {
      setError("");

      if (
        !handLandmarkerRef.current
      ) {
        setError(
          "Please wait until AI READY appears."
        );
        return;
      }

      if (
        !navigator.mediaDevices ||
        !navigator.mediaDevices.getUserMedia
      ) {
        setError(
          "Camera is not supported by this browser."
        );
        return;
      }

      const stream =
        await navigator.mediaDevices.getUserMedia(
          {
            video: {
              width: {
                ideal: cameraQuality === "high" ? 1920 : cameraQuality === "sd" ? 640 : 1280,
              },
              height: {
                ideal: cameraQuality === "high" ? 1080 : cameraQuality === "sd" ? 480 : 720,
              },
              facingMode: "user",
            },
            audio: false,
          }
        );

      streamRef.current =
        stream;

      if (!videoRef.current) {
        return;
      }

      videoRef.current.srcObject =
        stream;

      await videoRef.current.play();

      setCameraRunning(true);

      previousHandsRef.current =
        [];

      waveFramesRef.current =
        0;

      stableGestureRef.current =
        "";

      stableFramesRef.current =
        0;

      detectLoop();
    } catch (err) {
      console.error(
        "Camera error:",
        err
      );

      setError(
        err?.message ||
          "Camera access failed. Please allow camera permission."
      );
    }
  }

  /* =========================================================
     STOP CAMERA
  ========================================================= */

  function stopCamera() {
    if (animationRef.current) {
      cancelAnimationFrame(
        animationRef.current
      );

      animationRef.current =
        null;
    }

    if (streamRef.current) {
      streamRef.current
        .getTracks()
        .forEach((track) =>
          track.stop()
        );

      streamRef.current =
        null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject =
        null;
    }

    setCameraRunning(false);
    setHandDetected(false);
    setLandmarks(0);
    setGesture(
      "Waiting for hand..."
    );
    setConfidence(0);

    previousHandsRef.current =
      [];

    waveFramesRef.current =
      0;

    stableGestureRef.current =
      "";

    stableFramesRef.current =
      0;
  }

  /* =========================================================
     DRAW LANDMARKS
  ========================================================= */

  function drawLandmarks(allHands) {
    const canvas =
      canvasRef.current;

    const video =
      videoRef.current;

    if (!canvas || !video) return;

    canvas.width =
      video.videoWidth || 960;

    canvas.height =
      video.videoHeight || 720;

    const ctx =
      canvas.getContext("2d");

    ctx.clearRect(
      0,
      0,
      canvas.width,
      canvas.height
    );

    if (
      !allHands ||
      !allHands.length
    ) {
      return;
    }

    ctx.strokeStyle =
      "#00e5ff";

    ctx.fillStyle =
      "#ffffff";

    ctx.lineWidth = 3;

    allHands.forEach((points) => {
      CONNECTIONS.forEach(
        ([a, b]) => {
          const p1 =
            points[a];

          const p2 =
            points[b];

          if (!p1 || !p2) return;

          ctx.beginPath();

          ctx.moveTo(
            p1.x *
              canvas.width,
            p1.y *
              canvas.height
          );

          ctx.lineTo(
            p2.x *
              canvas.width,
            p2.y *
              canvas.height
          );

          ctx.stroke();
        }
      );

      points.forEach(
        (point) => {
          ctx.beginPath();

          ctx.arc(
            point.x *
              canvas.width,
            point.y *
              canvas.height,
            4,
            0,
            Math.PI * 2
          );

          ctx.fill();
        }
      );
    });
  }

  /* =========================================================
     WAVE DETECTION
  ========================================================= */

  function calculateWaving(
    currentHands
  ) {
    if (
      !currentHands ||
      currentHands.length < 2
    ) {
      previousHandsRef.current =
        currentHands || [];

      waveFramesRef.current =
        0;

      return false;
    }

    const previous =
      previousHandsRef.current;

    let moving = false;

    if (
      previous &&
      previous.length >= 2
    ) {
      for (
        let i = 0;
        i < 2;
        i++
      ) {
        if (
          !currentHands[i] ||
          !previous[i]
        ) {
          continue;
        }

        const movement =
          distance(
            currentHands[i][9],
            previous[i][9]
          );

        if (
          movement > 0.008
        ) {
          moving = true;
        }
      }
    }

    if (moving) {
      waveFramesRef.current++;
    } else {
      waveFramesRef.current =
        Math.max(
          0,
          waveFramesRef.current -
            1
        );
    }

    previousHandsRef.current =
      currentHands;

    return (
      waveFramesRef.current >= 4
    );
  }

  /* =========================================================
     ADD WORD
  ========================================================= */

  function addWord(word, sign, detectedConfidence = confidence) {
    if (!word) return;

    const now =
      Date.now();

    if (
      sign ===
        lastAddedRef.current &&
      now -
        lastAddedTimeRef.current <
        1300
    ) {
      return;
    }

    lastAddedRef.current =
      sign;

    lastAddedTimeRef.current =
      now;

    setSentence(
      (old) => [
        ...old,
        word,
      ]
    );

    setSessionAccepted((value) => value + 1);
    setRecognitionHistory((old) => [
      {
        sign,
        word,
        confidence: detectedConfidence,
        time: new Date().toLocaleTimeString(),
      },
      ...old,
    ].slice(0, 12));

    if (autoSpeakRef.current && lastAutoSpokenRef.current !== sign) {
      lastAutoSpokenRef.current = sign;
      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(word);
        utterance.rate = 0.85;
        window.speechSynthesis.speak(utterance);
      }
    }
  }

  /* =========================================================
     DETECTION LOOP
  ========================================================= */

  function detectLoop() {
    const video =
      videoRef.current;

    const detector =
      handLandmarkerRef.current;

    if (!video || !detector) {
      return;
    }

    if (recognitionPaused) {
      animationRef.current = requestAnimationFrame(detectLoop);
      return;
    }

    if (
      video.readyState < 2
    ) {
      animationRef.current =
        requestAnimationFrame(
          detectLoop
        );

      return;
    }

    try {
      const result =
        detector.detectForVideo(
          video,
          performance.now()
        );

      const detectedHands =
        result?.landmarks || [];

      if (
        detectedHands.length > 0
      ) {
        setHandDetected(true);
        setSessionDetected((value) => value + 1);

        setLandmarks(
          detectedHands.length *
            21
        );

        drawLandmarks(
          detectedHands
        );

        /* =============================================
           TWO HANDS
        ============================================= */

        if (
          detectedHands.length >= 2
        ) {
          const waving =
            calculateWaving(
              detectedHands
            );

          const prediction =
            classifyTwoHands(
              detectedHands[0],
              detectedHands[1],
              {
                isWaving: waving,
              }
            );

          if (prediction) {
            setGesture(
              prediction.name
            );
            setActiveDemo(prediction.name);

            setConfidence(
              prediction.confidence
            );

            if (
              stableGestureRef.current ===
              prediction.name
            ) {
              stableFramesRef.current++;
            } else {
              stableGestureRef.current =
                prediction.name;

              stableFramesRef.current =
                1;
            }

            /*
             * Two-hand gestures require
             * a little stability.
             */

            if (
              stableFramesRef.current >=
              8 && prediction.confidence >= confidenceThreshold
            ) {
              addWord(
                prediction.word,
                prediction.name,
                prediction.confidence
              );

              stableFramesRef.current =
                0;
            }
          } else {
            /*
             * Show two hands instead of
             * incorrectly saying thumbs up.
             */

            setGesture(
              "Two Hands Detected"
            );

            setConfidence(55);

            stableGestureRef.current =
              "";

            stableFramesRef.current =
              0;
          }
        } else {
          /* =============================================
             SINGLE HAND
          ============================================= */

          previousHandsRef.current =
            [];

          waveFramesRef.current =
            0;

          const prediction =
            classifySingleHand(
              detectedHands[0]
            );

          setGesture(
            prediction.name
          );
          setActiveDemo(prediction.name);

          setConfidence(
            prediction.confidence
          );

          if (prediction.word) {
            if (
              stableGestureRef.current ===
              prediction.name
            ) {
              stableFramesRef.current++;
            } else {
              stableGestureRef.current =
                prediction.name;

              stableFramesRef.current =
                1;
            }

            if (
              stableFramesRef.current >=
              12 && prediction.confidence >= confidenceThreshold
            ) {
              addWord(
                prediction.word,
                prediction.name,
                prediction.confidence
              );

              stableFramesRef.current =
                0;
            }
          }
        }
      } else {
        setHandDetected(false);

        setLandmarks(0);

        setGesture(
          "Place hand in camera"
        );

        setConfidence(0);

        stableGestureRef.current =
          "";

        stableFramesRef.current =
          0;

        previousHandsRef.current =
          [];

        waveFramesRef.current =
          0;

        drawLandmarks([]);
      }
    } catch (err) {
      console.error(
        "Detection error:",
        err
      );
    }

    animationRef.current =
      requestAnimationFrame(
        detectLoop
      );
  }

  /* =========================================================
     NEXT-LEVEL CONTROLS
  ========================================================= */

  function toggleRecognitionPause() {
    setRecognitionPaused((value) => !value);
  }

  function resetSession() {
    setRecognitionHistory([]);
    setSessionDetected(0);
    setSessionAccepted(0);
    setSessionSeconds(0);
    sessionStartedRef.current = cameraRunning ? Date.now() : null;
    clearSentence();
    setActiveDemo("");
  }

  async function toggleFullscreen() {
    const target = videoRef.current?.parentElement;
    if (!target) return;
    try {
      if (!document.fullscreenElement) await target.requestFullscreen();
      else await document.exitFullscreen();
    } catch (err) {
      console.warn("Fullscreen unavailable", err);
    }
  }

  function exportConversation() {
    const lines = [
      "SignAI Translator — Session Export",
      `Date: ${new Date().toLocaleString()}`,
      `Session time: ${Math.floor(sessionSeconds / 60)}m ${sessionSeconds % 60}s`,
      "",
      "Translated sentence:",
      formatSentence(sentence) || "No translated sentence.",
      "",
      "Recognition history:",
      ...recognitionHistory.map((item) => `${item.time} — ${item.sign} — ${item.confidence}%`),
    ];
    const blob = new Blob([lines.join("\\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "signai-conversation.txt";
    link.click();
    URL.revokeObjectURL(url);
  }

  function toggleTheme() {
    setThemeMode((mode) => mode === "dark" ? "light" : "dark");
  }

  useEffect(() => {
    if (recognitionRef.current) {
      recognitionRef.current.lang = speechLanguage;
    }
  }, [speechLanguage]);

  useEffect(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("signai-settings") || "{}");
      if (saved.themeMode) setThemeMode(saved.themeMode);
      if (typeof saved.mirrorCamera === "boolean") setMirrorCamera(saved.mirrorCamera);
      if (typeof saved.autoSpeak === "boolean") { setAutoSpeak(saved.autoSpeak); autoSpeakRef.current = saved.autoSpeak; }
      if (typeof saved.autoSlideshow === "boolean") setAutoSlideshow(saved.autoSlideshow);
      if (saved.slideshowSeconds) setSlideshowSeconds(Number(saved.slideshowSeconds));
      if (saved.speechLanguage) setSpeechLanguage(saved.speechLanguage);
      if (saved.cameraQuality) setCameraQuality(saved.cameraQuality);
      if (saved.confidenceThreshold) setConfidenceThreshold(Number(saved.confidenceThreshold));
      if (typeof saved.autoClearSentence === "boolean") setAutoClearSentence(saved.autoClearSentence);
      if (typeof saved.compactMode === "boolean") setCompactMode(saved.compactMode);
      if (typeof saved.reducedMotion === "boolean") setReducedMotion(saved.reducedMotion);
    } catch (err) {
      console.warn("Could not load saved settings", err);
    }
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem("signai-settings", JSON.stringify({
        themeMode, mirrorCamera, autoSpeak, autoSlideshow, slideshowSeconds,
        speechLanguage, cameraQuality, confidenceThreshold, autoClearSentence,
        compactMode, reducedMotion
      }));
    } catch (err) {
      console.warn("Could not save settings", err);
    }
  }, [themeMode, mirrorCamera, autoSpeak, autoSlideshow, slideshowSeconds, speechLanguage, cameraQuality, confidenceThreshold, autoClearSentence, compactMode, reducedMotion]);

  function resetSettings() {
    setThemeMode("dark");
    setMirrorCamera(true);
    setRecognitionPaused(false);
    setAutoSpeak(false);
    autoSpeakRef.current = false;
    setAutoSlideshow(true);
    setSlideshowSeconds(2.5);
    setSpeechLanguage("en-IN");
    setCameraQuality("hd");
    setConfidenceThreshold(60);
    setAutoClearSentence(false);
    setCompactMode(false);
    setReducedMotion(false);
  }

  /* =========================================================
     SPEAK SENTENCE
  ========================================================= */

  function speakSentence() {
    if (!sentence.length) {
      alert(
        "No translated sentence yet."
      );
      return;
    }

    if (
      !(
        "speechSynthesis" in
        window
      )
    ) {
      alert(
        "Speech is not supported."
      );
      return;
    }

    window.speechSynthesis.cancel();

    const speech =
      new SpeechSynthesisUtterance(
        formatSentence(sentence)
      );

    speech.rate = 0.85;
    speech.pitch = 1;
    speech.volume = 1;

    window.speechSynthesis.speak(
      speech
    );
  }

  /* =========================================================
     CLEAR SENTENCE
  ========================================================= */

  function clearSentence() {
    setSentence([]);

    lastAddedRef.current =
      "";

    lastAddedTimeRef.current =
      0;

    stableGestureRef.current =
      "";

    stableFramesRef.current =
      0;
    lastAutoSpokenRef.current = "";
  }

  /* =========================================================
     SPEECH
  ========================================================= */

  function startListening() {
    if (!speechSupported) {
      alert(
        "Speech recognition is not supported. Use Chrome or Edge."
      );
      return;
    }

    setError("");

    try {
      recognitionRef.current.start();
    } catch {
      console.log(
        "Speech recognition already running."
      );
    }
  }

  function stopListening() {
    if (
      recognitionRef.current
    ) {
      recognitionRef.current.stop();
    }

    setListening(false);
  }

  function clearSpeech() {
    setSpeechText("");
    setSignSequence([]);
  }

  /* =========================================================
     TEXT EDITING
  ========================================================= */

  function handleTextChange(event) {
    setSpeechText(
      event.target.value
    );
  }

  /* =========================================================
     TEXT → SIGNS
  ========================================================= */

  function convertTextToSigns(text) {
    if (!text.trim()) {
      stopDemoPlayback();
      setSignSequence([]);
      setActiveDemo("");
      setDemoIndex(0);
      return;
    }

    /*
     * SMART PHRASE → SIGN PARSER
     * --------------------------
     * Walks through the sentence from left to right and always chooses
     * the longest available phrase at the current position.
     *
     * Example:
     *   "thank you and i love you"
     * becomes:
     *   [THANK YOU] → [I LOVE YOU]
     *
     * The previous implementation extracted phrases in dictionary order,
     * which could change the user's sentence order.
     */

    const normalized = text
      .toLowerCase()
      .replace(/[“”"'’]/g, "")
      .replace(/[.,!?;:()[\]{}]+/g, " ")
      .replace(/\s+/g, " ")
      .trim();

    if (!normalized) {
      stopDemoPlayback();
      setSignSequence([]);
      setActiveDemo("");
      setDemoIndex(0);
      return;
    }

    /*
     * Aliases let natural sentences map to the existing realistic assets
     * without creating duplicate image files.
     */
    const phraseAliases = {
      "how are you": "how are you",
      "how r you": "how are you",

      "i am fine": "i am fine",
      "im fine": "i am fine",

      "i love you": "i love you",

      "belief trust": "belief trust",
      "belief or trust": "belief trust",

      "had food": "had food",

      "god bless": "god bless",

      "thank you": "thank you",
      "thanks": "thank you",

      "take care": "take care",
      "see you": "see you",

      "hello": "hello",
      "hi": "hello",

      "okay": "okay",
      "ok": "okay",

      "yes": "yes",
      "good": "good",
      "no": "no",
      "peace": "peace",
      "cool": "cool",
      "stop": "stop",
      "please": "please",
      "help": "help",
      "you": "you",
      "sorry": "sorry",
    };

    const phraseCandidates = Object.keys(phraseAliases)
      .sort(
        (a, b) =>
          b.split(" ").length - a.split(" ").length
      );

    const tokens = normalized
      .split(" ")
      .filter(Boolean);

    const connectorWords = new Set([
      "and",
      "then",
      "also",
    ]);

    const result = [];
    let index = 0;

    while (index < tokens.length) {
      let matchedPhrase = null;

      for (const candidate of phraseCandidates) {
        const candidateTokens =
          candidate.split(" ");

        if (
          index + candidateTokens.length >
          tokens.length
        ) {
          continue;
        }

        const matches =
          candidateTokens.every(
            (token, offset) =>
              tokens[index + offset] === token
          );

        if (matches) {
          matchedPhrase = candidate;
          break;
        }
      }

      if (matchedPhrase) {
        const dictionaryKey =
          phraseAliases[matchedPhrase];

        const entry =
          signDictionary[dictionaryKey];

        if (entry) {
          const image =
            getRealisticSignImage(entry.title);

          result.push({
            word: matchedPhrase,
            ...entry,
            image,
            supported: Boolean(image),
          });
        }

        index += matchedPhrase.split(" ").length;
        continue;
      }

      const word = tokens[index];

      /*
       * "and", "then", and "also" are natural sentence connectors.
       * They are omitted from the visual sequence because we do not
       * have separate realistic assets for them.
       */
      if (connectorWords.has(word)) {
        index += 1;
        continue;
      }

      const entry = signDictionary[word];

      if (entry) {
        const image =
          getRealisticSignImage(entry.title);

        result.push({
          word,
          ...entry,
          image,
          supported: Boolean(image),
        });
      } else {
        /*
         * Do not invent an emoji demonstration for unsupported words.
         * Keep the word as an informational step so the user knows
         * exactly which part still needs a realistic asset.
         */
        result.push({
          word,
          image: "",
          title: word.toUpperCase(),
          description:
            "No realistic demonstration image is available for this word yet.",
          supported: false,
        });
      }

      index += 1;
    }

    /*
     * The player should focus on realistic assets. If at least one
     * supported sign exists, unsupported words are kept out of the
     * visual playback but are counted separately below.
     */
    const supportedResult =
      result.filter(
        (item) => item.supported
      );

    const finalResult =
      supportedResult.length > 0
        ? supportedResult
        : result;

    stopDemoPlayback();
    setSignSequence(finalResult);
    setDemoIndex(0);

    if (finalResult[0]?.title) {
      setActiveDemo(
        finalResult[0].title
      );
    } else {
      setActiveDemo("");
    }
  }

  function generateSignsFromSpeech() {
    convertTextToSigns(
      speechText
    );
  }

  const demoItems = signSequence.filter((item) => item.image);

  function stopDemoPlayback() {
    if (demoTimerRef.current) {
      window.clearInterval(demoTimerRef.current);
      demoTimerRef.current = null;
    }
    setDemoPlaying(false);
  }

  function selectDemoStep(index) {
    if (!demoItems.length) return;
    const safeIndex = Math.max(0, Math.min(index, demoItems.length - 1));
    setDemoIndex(safeIndex);
    setActiveDemo(demoItems[safeIndex].title);
  }

  function nextDemoStep() {
    if (!demoItems.length) return;
    selectDemoStep((demoIndex + 1) % demoItems.length);
  }

  function previousDemoStep() {
    if (!demoItems.length) return;
    selectDemoStep((demoIndex - 1 + demoItems.length) % demoItems.length);
  }

  function toggleDemoPlayback() {
    if (!demoItems.length) return;
    if (demoPlaying) {
      stopDemoPlayback();
      return;
    }
    setDemoPlaying(true);
  }

  function replayDemo() {
    if (!demoItems.length) return;
    selectDemoStep(0);
    setDemoPlaying(true);
  }

  useEffect(() => {
    if (!demoPlaying || demoItems.length <= 1) {
      if (demoTimerRef.current) {
        window.clearInterval(demoTimerRef.current);
        demoTimerRef.current = null;
      }
      if (demoPlaying && demoItems.length <= 1) setDemoPlaying(false);
      return undefined;
    }

    demoTimerRef.current = window.setInterval(() => {
      setDemoIndex((prev) => {
        const next = (prev + 1) % demoItems.length;
        setActiveDemo(demoItems[next].title);
        return next;
      });
    }, demoSpeed);

    return () => {
      if (demoTimerRef.current) {
        window.clearInterval(demoTimerRef.current);
        demoTimerRef.current = null;
      }
    };
  }, [demoPlaying, slideshowSeconds, signSequence]);

  useEffect(() => {
    if (!demoItems.length) {
      setDemoIndex(0);
      return;
    }
    const current = demoItems.findIndex((item) => item.title === activeDemo);
    if (current >= 0) setDemoIndex(current);
    else selectDemoStep(0);
  }, [signSequence, activeDemo]);

  useEffect(() => {
    if (autoSlideshow && signSequence.length > 2 && !demoPlaying) {
      setDemoIndex(0);
      setActiveDemo(signSequence[0]?.title || "");
      setDemoPlaying(true);
    }
  }, [signSequence, autoSlideshow]);

  function clearSigns() {
    stopDemoPlayback();
    setSignSequence([]);
  }

  /* =========================================================
     RENDER
  ========================================================= */

  return (
    <div className={`app ${themeMode === "light" ? "theme-light" : "theme-dark"} ${compactMode ? "compact-mode" : ""} ${reducedMotion ? "reduced-motion" : ""}`}>

      {showSplash && (
        <div className="signai-splash" role="status" aria-label="SignAI starting">
          <div className="signai-splash-glow" />
          <div className="signai-splash-content">
            <div className="signai-splash-logo">
              <img src={asset("images/signai-logo.png")} alt="SignAI" />
            </div>
            <h1>SignAI</h1>
            <p>Sign Language Translator</p>
            <div className="signai-splash-dots" aria-hidden="true">
              <i />
              <i />
              <i />
            </div>
            <span className="signai-splash-powered">AI POWERED</span>
          </div>
        </div>
      )}
      <style>{`
        .signai-splash { position:fixed; inset:0; z-index:100000; display:flex; align-items:center; justify-content:center; overflow:hidden; background:radial-gradient(circle at center, rgba(80,120,255,.16), rgba(5,8,18,.98) 58%, #03050a 100%); animation:signaiSplashIn .35s ease-out both; }
        .signai-splash-glow { position:absolute; width:430px; height:430px; border-radius:50%; background:radial-gradient(circle, rgba(90,130,255,.24), rgba(90,130,255,.05) 48%, transparent 72%); filter:blur(6px); animation:signaiSplashGlow 2.2s ease-in-out infinite; }
        .signai-splash-content { position:relative; z-index:2; display:flex; flex-direction:column; align-items:center; text-align:center; color:#fff; animation:signaiSplashContent .7s ease-out both; }
        .signai-splash-logo { width:100px; height:100px; display:flex; align-items:center; justify-content:center; border-radius:30px; background:linear-gradient(135deg,#6c8cff,#7657ff); box-shadow:0 0 40px rgba(90,120,255,.42),0 20px 60px rgba(0,0,0,.45); animation:signaiSplashLogo 1.8s ease-in-out infinite; }
        .signai-splash-logo span { font-size:48px; line-height:1; }
        .signai-splash-content h1 { margin:24px 0 5px; font-size:38px; font-weight:800; letter-spacing:-1px; }
        .signai-splash-content p { margin:0; color:rgba(255,255,255,.65); font-size:15px; }
        .signai-splash-dots { display:flex; gap:7px; margin-top:30px; }
        .signai-splash-dots i { width:7px; height:7px; border-radius:50%; background:#fff; opacity:.25; animation:signaiSplashDot 1.2s ease-in-out infinite; }
        .signai-splash-dots i:nth-child(2){animation-delay:.15s}.signai-splash-dots i:nth-child(3){animation-delay:.3s}
        .signai-splash-powered { margin-top:20px; font-size:10px; font-weight:700; letter-spacing:2px; color:rgba(255,255,255,.4); }
        @keyframes signaiSplashIn { from{opacity:0} to{opacity:1} }
        @keyframes signaiSplashContent { from{opacity:0;transform:translateY(16px) scale(.96)} to{opacity:1;transform:none} }
        @keyframes signaiSplashLogo { 0%,100%{transform:scale(1)} 50%{transform:scale(1.045)} }
        @keyframes signaiSplashGlow { 0%,100%{transform:scale(.92);opacity:.55} 50%{transform:scale(1.08);opacity:.9} }
        @keyframes signaiSplashDot { 0%,80%,100%{transform:scale(.7);opacity:.25} 40%{transform:scale(1);opacity:1} }
        .theme-light .signai-splash { background:radial-gradient(circle at center, rgba(100,130,255,.12), #f7f9ff 65%, #eef2ff 100%); }
        .theme-light .signai-splash-content { color:#111827; }
        .theme-light .signai-splash-content p { color:rgba(17,24,39,.58); }
        .theme-light .signai-splash-powered { color:rgba(17,24,39,.4); }
        .theme-light .signai-splash-dots i { background:#111827; }
        @media(max-width:600px){ .signai-splash-logo{width:84px;height:84px;border-radius:25px}.signai-splash-logo span{font-size:40px}.signai-splash-content h1{font-size:32px}.signai-splash-content p{font-size:14px} }
        .topbar-actions { display:flex !important; align-items:center !important; justify-content:flex-end !important; gap:10px !important; flex-wrap:wrap !important; min-width:0; }
        .topbar-actions .settings-button { min-width:92px; width:auto !important; flex:0 0 auto; white-space:nowrap; }
        .topbar-actions .icon-button { flex:0 0 auto; }
        .settings-panel { position:relative; z-index:20; margin:18px 0 26px; padding:22px; border:1px solid rgba(120,160,255,.22); border-radius:22px; background:rgba(10,18,34,.94); box-shadow:0 18px 50px rgba(0,0,0,.28); backdrop-filter:blur(18px); }
        .theme-light .settings-panel { background:rgba(255,255,255,.96); }
        .settings-header { display:flex; align-items:center; justify-content:space-between; gap:18px; margin-bottom:18px; }
        .settings-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
        .settings-group { padding:16px; border:1px solid rgba(120,160,255,.16); border-radius:16px; background:rgba(255,255,255,.035); }
        .theme-light .settings-group { background:rgba(20,40,80,.035); }
        .settings-group h3 { margin:0 0 12px; font-size:15px; }
        .setting-row { min-height:44px; display:flex; align-items:center; justify-content:space-between; gap:14px; padding:8px 0; }
        .setting-row span { flex:1; }
        .setting-row select { min-width:145px; max-width:190px; }
        .setting-row input[type="range"] { width:145px; }
        .settings-footer { display:flex; align-items:center; justify-content:space-between; gap:12px; margin-top:18px; padding-top:14px; border-top:1px solid rgba(120,160,255,.14); font-size:12px; opacity:.82; }
        .reduced-motion *, .reduced-motion *::before, .reduced-motion *::after { animation-duration:0.01ms !important; animation-iteration-count:1 !important; transition-duration:0.01ms !important; scroll-behavior:auto !important; }
        .compact-mode .container { max-width:1180px; }
        @media (max-width:800px) { .settings-grid { grid-template-columns:1fr; } .settings-header, .settings-footer { align-items:flex-start; flex-direction:column; } .topbar-actions { width:100%; } }
      `}</style>

      <style>{`
        /* FINAL CLEAN APP LAYOUT */
        .app { min-height:100vh; overflow-x:hidden; }
        .topbar { position:sticky !important; top:0; z-index:100; min-height:68px; padding:10px 24px !important; display:flex !important; align-items:center !important; justify-content:space-between !important; gap:20px !important; }
        .logo { display:flex !important; align-items:center !important; gap:10px !important; min-width:0; }
        .logo-image { width:40px !important; height:40px !important; object-fit:contain !important; border-radius:10px !important; flex:0 0 40px !important; }
        .logo > span { font-size:17px; font-weight:750; white-space:nowrap; }
        .topbar-actions { display:flex !important; align-items:center !important; justify-content:flex-end !important; gap:8px !important; flex-wrap:nowrap !important; }
        .settings-button { min-width:110px !important; height:40px !important; }
        .container { width:min(100% - 40px, 1040px) !important; margin:0 auto !important; padding:30px 0 60px !important; }
        .hero { text-align:center !important; padding:24px 16px 30px !important; margin:0 auto 20px !important; }
        .hero .badge { display:inline-flex; margin-bottom:14px; }
        .hero-logo { width:88px !important; height:88px !important; margin:12px auto 16px !important; border-radius:20px !important; overflow:hidden !important; background:transparent !important; box-shadow:0 12px 35px rgba(0,0,0,.20) !important; }
        .hero-logo-image { width:100% !important; height:100% !important; object-fit:contain !important; display:block !important; }
        .hero h1 { margin:0 0 10px !important; font-size:clamp(28px,4vw,44px) !important; line-height:1.08 !important; }
        .hero p { max-width:650px; margin:0 auto 8px !important; }
        .card, .recognition-card { width:100% !important; box-sizing:border-box !important; margin:0 0 20px !important; padding:24px !important; border-radius:20px !important; }
        .card h2, .recognition-card h2 { margin-top:0 !important; }
        .camera-container { width:min(100%, 820px) !important; aspect-ratio:16/9 !important; min-height:0 !important; margin:18px auto !important; overflow:hidden !important; border-radius:18px !important; position:relative !important; }
        .camera-video, .landmark-canvas { width:100% !important; height:100% !important; object-fit:cover !important; }
        .camera-off { position:absolute !important; inset:0 !important; display:flex !important; flex-direction:column !important; align-items:center !important; justify-content:center !important; text-align:center !important; padding:20px !important; }
        .camera-icon { width:68px !important; height:68px !important; margin-bottom:10px !important; }
        .camera-logo-image { width:100% !important; height:100% !important; object-fit:contain !important; }
        .buttons { display:flex !important; flex-wrap:wrap !important; justify-content:center !important; gap:10px !important; margin-top:16px !important; }
        .buttons button { min-height:42px !important; }
        .stats { display:grid !important; grid-template-columns:repeat(3,minmax(0,1fr)) !important; gap:12px !important; margin-top:18px !important; }
        .stat { min-width:0 !important; }
        .settings-panel { position:fixed !important; inset:78px 20px 20px auto !important; width:min(720px,calc(100vw - 40px)) !important; max-height:calc(100vh - 98px) !important; overflow:auto !important; z-index:1000 !important; margin:0 !important; }
        .settings-panel::before { content:""; position:fixed; inset:0; z-index:-1; background:rgba(0,0,0,.45); backdrop-filter:blur(3px); }
        .settings-grid { grid-template-columns:repeat(2,minmax(0,1fr)) !important; }
        .settings-group { min-width:0 !important; }
        .signai-splash-logo img { width:100% !important; height:100% !important; object-fit:contain !important; border-radius:inherit !important; }
        .signai-splash-logo { background:transparent !important; }
        .signai-splash-logo span { display:none !important; }
        .signai-splash { pointer-events:auto !important; }
        @media (max-width:760px) {
          .topbar { padding:10px 14px !important; }
          .topbar-actions .status { display:none !important; }
          .settings-button { min-width:44px !important; font-size:0 !important; padding:0 12px !important; }
          .settings-button::before { content:"⚙"; font-size:18px; }
          .container { width:min(100% - 24px, 680px) !important; padding-top:20px !important; }
          .hero { padding:16px 8px 24px !important; }
          .card, .recognition-card { padding:18px !important; border-radius:16px !important; }
          .stats { grid-template-columns:1fr !important; }
          .settings-panel { inset:70px 12px 12px 12px !important; width:auto !important; max-height:calc(100vh - 82px) !important; }
          .settings-grid { grid-template-columns:1fr !important; }
        }
      `}</style>

      {/* ===================================================
          ENTRY / TOP BAR
      =================================================== */}

      <header className="topbar">

        <div className="logo">
          <img className="logo-image" src={asset("images/signai-logo.png")} alt="SignAI" />
          <span>SignAI Translator</span>
        </div>

        <div className="topbar-actions" style={{ display: "flex", alignItems: "center", justifyContent: "flex-end", gap: "10px", flexWrap: "wrap" }}>
          <button className="icon-button settings-button" onClick={() => setSettingsOpen((v) => !v)} title="Settings" aria-label="Settings">Settings</button>
          <button className="icon-button" onClick={toggleTheme} title="Toggle theme">
            {themeMode === "dark" ? "☀️" : "🌙"}
          </button>
          <div className="status">
            {status === "AI READY"
              ? "🟢 AI READY"
              : "🟡 " + status}
          </div>
        </div>

      </header>

      <main className="container">

        {settingsOpen && (
          <section className="settings-panel" aria-label="Application settings">
            <div className="settings-header">
              <div>
                <h2>Settings</h2>
                <p>Customize camera, AI recognition, speech, demonstrations, and appearance.</p>
              </div>
              <button className="secondary settings-close" onClick={() => setSettingsOpen(false)}>Close</button>
            </div>

            <div className="settings-grid">
              <div className="settings-group">
                <h3>Camera and AI</h3>
                <label className="setting-row"><span>Mirror camera</span><input type="checkbox" checked={mirrorCamera} onChange={(e) => setMirrorCamera(e.target.checked)} /></label>
                <label className="setting-row"><span>Pause AI recognition</span><input type="checkbox" checked={recognitionPaused} onChange={(e) => setRecognitionPaused(e.target.checked)} /></label>
                <label className="setting-row"><span>Camera quality</span><select value={cameraQuality} onChange={(e) => setCameraQuality(e.target.value)}><option value="sd">SD - faster</option><option value="hd">HD - recommended</option><option value="high">Full HD - detailed</option></select></label>
                <label className="setting-row"><span>Minimum confidence: {confidenceThreshold}%</span><input type="range" min="40" max="90" step="5" value={confidenceThreshold} onChange={(e) => setConfidenceThreshold(Number(e.target.value))} /></label>
              </div>

              <div className="settings-group">
                <h3>Speech</h3>
                <label className="setting-row"><span>Auto speak recognized signs</span><input type="checkbox" checked={autoSpeak} onChange={(e) => { const v = e.target.checked; setAutoSpeak(v); autoSpeakRef.current = v; }} /></label>
                <label className="setting-row"><span>Speech recognition language</span><select value={speechLanguage} onChange={(e) => setSpeechLanguage(e.target.value)}><option value="en-IN">English (India)</option><option value="en-US">English (US)</option><option value="en-GB">English (UK)</option></select></label>
                <label className="setting-row"><span>Clear sentence after speaking</span><input type="checkbox" checked={autoClearSentence} onChange={(e) => setAutoClearSentence(e.target.checked)} /></label>
              </div>

              <div className="settings-group">
                <h3>Sign demonstration</h3>
                <label className="setting-row"><span>Automatic slideshow for 3+ signs</span><input type="checkbox" checked={autoSlideshow} onChange={(e) => setAutoSlideshow(e.target.checked)} /></label>
                <label className="setting-row"><span>Slideshow speed</span><select value={slideshowSeconds} onChange={(e) => setSlideshowSeconds(Number(e.target.value))}><option value="1.5">1.5 seconds</option><option value="2.5">2.5 seconds</option><option value="4">4 seconds</option><option value="6">6 seconds</option></select></label>
                <label className="setting-row"><span>Demo animation speed</span><select value={demoSpeed} onChange={(e) => setDemoSpeed(Number(e.target.value))}><option value="900">Fast</option><option value="1800">Normal</option><option value="2800">Slow</option></select></label>
              </div>

              <div className="settings-group">
                <h3>Appearance and accessibility</h3>
                <label className="setting-row"><span>Theme</span><select value={themeMode} onChange={(e) => setThemeMode(e.target.value)}><option value="dark">Dark</option><option value="light">Light</option></select></label>
                <label className="setting-row"><span>Compact layout</span><input type="checkbox" checked={compactMode} onChange={(e) => setCompactMode(e.target.checked)} /></label>
                <label className="setting-row"><span>Reduce animations</span><input type="checkbox" checked={reducedMotion} onChange={(e) => setReducedMotion(e.target.checked)} /></label>
              </div>
            </div>

            <div className="settings-footer">
              <button className="secondary" onClick={resetSettings}>Reset Settings</button>
              <span>Settings are saved automatically on this device.</span>
            </div>
          </section>
        )}


        {/* =================================================
            ENTRY SCREEN
        ================================================= */}

        <section className="hero">

          <div className="badge">
            AI-POWERED REAL-TIME TRANSLATOR
          </div>

          <div
            className="hero-logo"
            aria-label="SignAI logo"
          >
            🤟
          </div>

          <h1>
            Sign Language Translator
          </h1>

          <p>
            Bidirectional communication
            between sign language and speech.
          </p>

          <p className="subtitle">
            Camera → Sign → Text → Speech
            <br />
            Speech → Text → Sign
          </p>

        </section>

        {/* =================================================
            SIGN → SPEECH
        ================================================= */}

        <section className="card">

          <h2>
            🤟 Sign → Speech
          </h2>

          <p className="subtitle">
            Show one or two supported hand
            signs to the camera.
          </p>

          <div className="camera-container">

            <video
              ref={videoRef}
              className={`camera-video ${mirrorCamera ? "mirror" : ""}`}
              autoPlay
              muted
              playsInline
            />

            <canvas
              ref={canvasRef}
              className={`landmark-canvas ${mirrorCamera ? "mirror" : ""}`}
            />

            {!cameraRunning && (
              <div className="camera-off">

                <div className="camera-icon">
                  <img src={asset("images/signai-logo.png")} alt="SignAI" className="camera-logo-image" />
                </div>

                <h2>
                  Camera is Off
                </h2>

                <p>
                  Click Start Camera
                </p>

              </div>
            )}

          </div>

          <div className="buttons">
            {!cameraRunning ? (
              <button className="primary" onClick={startCamera}>📷 Start Camera</button>
            ) : (
              <button className="danger" onClick={stopCamera}>⏹ Stop Camera</button>
            )}
            <button className="secondary" onClick={() => setMirrorCamera((v) => !v)}>
              {mirrorCamera ? "🪞 Mirror ON" : "🪞 Mirror OFF"}
            </button>
            <button className="secondary" onClick={toggleRecognitionPause} disabled={!cameraRunning}>
              {recognitionPaused ? "▶️ Resume AI" : "⏸ Pause AI"}
            </button>
            <button className="secondary" onClick={toggleFullscreen} disabled={!cameraRunning}>⛶ Fullscreen</button>
            <button className="secondary" onClick={resetSession}>↻ Reset Session</button>
          </div>

          {error && (
            <div className="error">
              ⚠️ {error}
            </div>
          )}

          <div className="stats">

            <div className="stat">
              <span>
                AI STATUS
              </span>

              <strong>
                {status}
              </strong>
            </div>

            <div className="stat">
              <span>
                HANDS
              </span>

              <strong>
                {handDetected
                  ? "✓ DETECTED"
                  : "NOT DETECTED"}
              </strong>
            </div>

            <div className="stat">
              <span>
                LANDMARKS
              </span>

              <strong>
                {landmarks}
              </strong>
            </div>

          </div>

        </section>

        {/* =================================================
            RECOGNITION
        ================================================= */}

        <section className="recognition-card">

          <div className="brain">
            🧠
          </div>

          <p>
            AI SIGN RECOGNITION
          </p>

          <h2>
            {gesture}
          </h2>

          <div className="confidence-row">
            <div className="confidence">Confidence: {confidence}%</div>
            <span className={`confidence-badge ${confidenceLevel(confidence).className}`}>
              {confidenceLevel(confidence).label}
            </span>
          </div>
          <div className="guidance">💡 {getGuidance(landmarks / 21, gesture)}</div>

          <div className="progress">

            <div
              style={{
                width:
                  `${confidence}%`,
              }}
            />

          </div>

        </section>

        {/* =================================================
            SENTENCE
        ================================================= */}

        <section className="card">

          <h2>
            📝 Translated Sentence
          </h2>

          <div className="sentence-box">

            {sentence.length
              ? formatSentence(sentence)
              : "Your sign translation will appear here."}

          </div>

          <div className="buttons">

            <button
              className="primary"
              onClick={
                speakSentence
              }
            >
              🔊 Speak Sentence
            </button>

            <button
              className="danger"
              onClick={
                clearSentence
              }
            >
              🗑 Clear
            </button>

            <button
              className={`secondary ${autoSpeak ? "active-toggle" : ""}`}
              onClick={() => {
                setAutoSpeak((value) => {
                  const next = !value;
                  autoSpeakRef.current = next;
                  return next;
                });
              }}
            >
              {autoSpeak ? "🔊 Auto Speak ON" : "🔇 Auto Speak OFF"}
            </button>

            <button className="secondary" onClick={exportConversation}>📥 Export Session</button>

          </div>

        </section>

        {/* =================================================
            SESSION DASHBOARD
        ================================================= */}
        <section className="card dashboard-card">
          <div className="section-heading-row">
            <div>
              <h2>📊 Live Session Analytics</h2>
              <p className="subtitle">Track recognition quality without changing the existing translation flow.</p>
            </div>
            <span className="live-chip">● LIVE</span>
          </div>
          <div className="analytics-grid">
            <div className="analytics-item"><span>SESSION TIME</span><strong>{String(Math.floor(sessionSeconds / 60)).padStart(2,"0")}:{String(sessionSeconds % 60).padStart(2,"0")}</strong></div>
            <div className="analytics-item"><span>DETECTIONS</span><strong>{sessionDetected}</strong></div>
            <div className="analytics-item"><span>ACCEPTED</span><strong>{sessionAccepted}</strong></div>
            <div className="analytics-item"><span>ACCEPT RATE</span><strong>{sessionDetected ? Math.round((sessionAccepted / sessionDetected) * 100) : 0}%</strong></div>
          </div>
          <div className="history-header"><strong>Recent Recognitions</strong><span>{recognitionHistory.length} / 12</span></div>
          <div className="history-list">
            {recognitionHistory.length ? recognitionHistory.map((item, index) => (
              <div className="history-item" key={`${item.time}-${item.sign}-${index}`}>
                <span className="history-rank">{index + 1}</span>
                <strong>{item.sign}</strong>
                <span>{item.time}</span>
                <b>{item.confidence}%</b>
              </div>
            )) : <div className="history-empty">No accepted signs yet. Hold a supported gesture steady.</div>}
          </div>
        </section>

        {/* =================================================
            SPEECH → TEXT
        ================================================= */}

        <section className="card reverse-card">

          <h2>
            🎤 Speech → Text
          </h2>

          <p className="subtitle">
            Speak using your microphone,
            or type/edit the text manually.
          </p>

          {!speechSupported && (
            <div className="error">
              ⚠️ Speech recognition is not
              supported. Use Chrome or Edge.
            </div>
          )}

          <div className="speech-status">
            {listening
              ? "🔴 Listening..."
              : "⚪ Microphone stopped"}
          </div>

          <textarea
            className="speech-box"
            value={speechText}
            onChange={
              handleTextChange
            }
            placeholder="Speak something or type your text here..."
            rows={5}
          />

          <div className="buttons">

            {!listening ? (
              <button
                className="primary"
                onClick={
                  startListening
                }
              >
                🎤 Start Speaking
              </button>
            ) : (
              <button
                className="danger"
                onClick={
                  stopListening
                }
              >
                ⏹ Stop Listening
              </button>
            )}

            <button
              className="secondary"
              onClick={
                clearSpeech
              }
            >
              🗑 Clear Text
            </button>

            <button className="secondary" onClick={generateSignsFromSpeech} disabled={!speechText.trim()}>
              🤖 Preview AI Signs
            </button>

          </div>

          <p
            className="subtitle"
            style={{
              marginTop: "14px",
            }}
          >
            ✏️ Edit the recognized text
            or type your own sentence.
          </p>

        </section>

        {/* =================================================
            TEXT → SIGN
        ================================================= */}

        <section className="card reverse-card">

          <h2>
            🖐️ Text → Sign Language
          </h2>

          <p className="subtitle">
            Convert your typed or spoken text
            into a visual sign sequence.
          </p>

          <textarea
            className="speech-box"
            value={speechText}
            onChange={
              handleTextChange
            }
            placeholder="Type your sentence here..."
            rows={5}
          />

          <div className="buttons">

            <button
              className="primary"
              onClick={
                generateSignsFromSpeech
              }
            >
              🖐️ Convert to Signs
            </button>

            <button
              className="secondary"
              onClick={
                clearSigns
              }
            >
              🗑 Clear Signs
            </button>

          </div>

          {demoItems.length > 0 && activeDemo && getRealisticSignImage(activeDemo) && (
            <div className="active-demo-panel next-level-demo">
              <div className="active-demo-copy">
                <div className="demo-kicker">AI REALISTIC SIGN SEQUENCE</div>
                <h3>{activeDemo}</h3>
                <p>Follow the realistic hand-sign sequence step by step.</p>

                <div className="demo-progress-line">
                  <span>{demoIndex + 1} / {demoItems.length}</span>
                  <span>{demoPlaying ? "Playing" : "Paused"}</span>
                </div>

                <div className="demo-step-strip">
                  {demoItems.map((item, index) => (
                    <button
                      key={`${item.title}-${index}`}
                      type="button"
                      className={demoIndex === index ? "demo-step-chip active" : "demo-step-chip"}
                      onClick={() => { stopDemoPlayback(); selectDemoStep(index); }}
                    >
                      <span>{index + 1}</span>
                      {item.title}
                    </button>
                  ))}
                </div>

                <div className="demo-controls">
                  <button type="button" className="secondary" onClick={previousDemoStep}>◀ Previous</button>
                  <button type="button" className="primary" onClick={toggleDemoPlayback}>{demoPlaying ? "⏸ Pause" : "▶ Play Sequence"}</button>
                  <button type="button" className="secondary" onClick={nextDemoStep}>Next ▶</button>
                  <button type="button" className="secondary" onClick={replayDemo}>🔁 Replay</button>
                </div>

                <label className="demo-speed-control">
                  <span>Animation speed</span>
                  <select value={demoSpeed} onChange={(e) => setDemoSpeed(Number(e.target.value))}>
                    <option value={2600}>Slow · 2.6 sec</option>
                    <option value={1800}>Normal · 1.8 sec</option>
                    <option value={1200}>Fast · 1.2 sec</option>
                  </select>
                </label>
              </div>

              <div className="active-demo-image-wrap sequence-player-image">
                <div className="sequence-image-badge">SIGN {demoIndex + 1}</div>
                <img src={getRealisticSignImage(activeDemo)} alt={`${activeDemo} realistic demonstration`} className="active-demo-image" />
                <div className="sequence-image-caption">{activeDemo}</div>
              </div>
            </div>
          )}

          {signSequence.length > 0 && (
            <div className="sign-sequence">

              <h3>
                🤖 AI Realistic Sign Demonstration
              </h3>

              <div className="sign-animation-area">

                {signSequence.map(
                  (sign, index) => (
                    <div
                      className={
                        "sign-step " +
                        (
                          sign.supported
                            ? "supported"
                            : "unsupported"
                        )
                      }
                      key={
                        `${sign.word}-${index}`
                      }
                    >

                      <div className="step-number">
                        {index + 1}
                      </div>

                      <div className="big-sign realistic-sequence-sign">
                        {sign.image ? (
                          <img
                            src={sign.image}
                            alt={`${sign.title} realistic sign`}
                            className="sequence-sign-image"
                            loading="lazy"
                          />
                        ) : (
                          <div className="sequence-unsupported">
                            🔤
                          </div>
                        )}
                      </div>

                      <strong>
                        {sign.title}
                      </strong>

                      <small>
                        {sign.description}
                      </small>

                    </div>
                  )
                )}

              </div>

            </div>
          )}

        </section>

        {/* =================================================
            AI REALISTIC SIGN DEMONSTRATION
        ================================================= */}

        <section className="card realistic-sign-card">
          <div className="realistic-sign-header">
            <div>
              <h2>🤖 AI Realistic Sign Demonstration</h2>
              <p className="subtitle">
                Realistic visual demonstrations for the supported sign vocabulary.
              </p>
            </div>
          </div>

          <div className="realistic-sign-grid">
            {Object.entries(realisticSignImages).map(([title, image]) => (
              <button className="realistic-sign-item" key={title} onClick={() => { stopDemoPlayback(); setActiveDemo(title); }} type="button">
                <div className="realistic-image-wrapper">
                  <img
                    src={image}
                    alt={`${title} sign demonstration`}
                    className="realistic-sign-image"
                    loading="lazy"
                  />
                </div>
                <div className="realistic-sign-info">
                  <strong>{title}</strong>
                  <small>AI realistic hand demonstration</small>
                </div>
              </button>
            ))}
          </div>

          <div className="realistic-sign-note">
            🤖 The images are visual references for learning and practicing the signs.
          </div>
        </section>

        {/* =================================================
            AI TRAINING LAB
        ================================================= */}
        <TrainingLab />

        {/* =================================================
            PIPELINE
        ================================================= */}

        <section className="card">

          <h2>
            🔄 Translation Pipeline
          </h2>

          <div className="pipeline">

            <div>
              📷
              <strong>
                Camera
              </strong>
            </div>

            <div>
              ✋
              <strong>
                Landmarks
              </strong>
            </div>

            <div>
              🧠
              <strong>
                AI
              </strong>
            </div>

            <div>
              📝
              <strong>
                Text
              </strong>
            </div>

            <div>
              🔊
              <strong>
                Speech
              </strong>
            </div>

          </div>

        </section>

      </main>

      <footer>
        AI Sign Language to Speech &
        Speech to Sign Language Translator
      </footer>

    </div>
  );
}

/* =========================================================
   AI TRAINING LAB
   Collects normalized MediaPipe landmarks in the browser.
   One hand = 63 features, two hands = 126 features.
========================================================= */
const TRAINING_LABELS = [
  "HELLO", "YES", "NO", "OKAY", "PEACE", "COOL",
  "BELIEF / TRUST", "I LOVE YOU", "I AM FINE", "SORRY",
  "HOW ARE YOU?", "HAD FOOD", "GOD BLESS", "THANK YOU",
  "YOU", "STOP", "SEE YOU", "TAKE CARE", "PLEASE", "HELP"
];

function normalizeTrainingHand(hand) {
  if (!hand || hand.length !== 21) return null;
  const wrist = hand[0];
  const scale = distance(hand[0], hand[9]) || 1;
  return hand.flatMap((p) => [
    (p.x - wrist.x) / scale,
    (p.y - wrist.y) / scale,
    (p.z - wrist.z) / scale,
  ]);
}

function makeTrainingFeatures(hands) {
  if (!hands || !hands.length) return null;
  const first = normalizeTrainingHand(hands[0]);
  if (!first) return null;
  if (hands.length < 2) return first;
  const second = normalizeTrainingHand(hands[1]);
  if (!second) return null;
  return [...first, ...second];
}

function TrainingLab() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const detectorRef = useRef(null);
  const streamRef = useRef(null);
  const rafRef = useRef(null);
  const collectingRef = useRef(false);
  const samplesRef = useRef([]);
  const lastCaptureRef = useRef(0);

  const [open, setOpen] = useState(false);
  const [ready, setReady] = useState(false);
  const [running, setRunning] = useState(false);
  const [collecting, setCollecting] = useState(false);
  const [label, setLabel] = useState(TRAINING_LABELS[0]);
  const [samples, setSamples] = useState([]);
  const [hands, setHands] = useState(0);
  const [message, setMessage] = useState("Training Lab is ready to collect samples.");
  const [target, setTarget] = useState(100);

  useEffect(() => {
    return () => stopLab();
  }, []);

  function drawTrainingHands(allHands) {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    canvas.width = video.videoWidth || 960;
    canvas.height = video.videoHeight || 720;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#00e5ff";
    ctx.fillStyle = "#ffffff";
    ctx.lineWidth = 3;
    allHands.forEach((points) => {
      CONNECTIONS.forEach(([a, b]) => {
        const p1 = points[a], p2 = points[b];
        if (!p1 || !p2) return;
        ctx.beginPath();
        ctx.moveTo(p1.x * canvas.width, p1.y * canvas.height);
        ctx.lineTo(p2.x * canvas.width, p2.y * canvas.height);
        ctx.stroke();
      });
      points.forEach((p) => {
        ctx.beginPath();
        ctx.arc(p.x * canvas.width, p.y * canvas.height, 4, 0, Math.PI * 2);
        ctx.fill();
      });
    });
  }

  async function openLab() {
    setOpen(true);
    if (detectorRef.current) return;
    try {
      setMessage("Loading MediaPipe training detector...");
      const vision = await FilesetResolver.forVisionTasks(
        "./wasm"
      );
      detectorRef.current = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_URL },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
      setReady(true);
      setMessage("Detector ready. Start the training camera.");
    } catch (err) {
      console.error(err);
      setMessage(`Training detector failed: ${err?.message || "Unknown error"}`);
    }
  }

  async function startLabCamera() {
    try {
      if (!detectorRef.current) await openLab();
      if (!detectorRef.current) return;
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      setRunning(true);
      setMessage("Camera running. Hold the selected sign steady.");
      labLoop();
    } catch (err) {
      console.error(err);
      setMessage(`Camera failed: ${err?.message || "Permission denied"}`);
    }
  }

  function stopLab() {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    collectingRef.current = false;
    setCollecting(false);
    setRunning(false);
  }

  function labLoop() {
    const video = videoRef.current;
    const detector = detectorRef.current;
    if (!video || !detector || !running && !streamRef.current) return;
    if (video.readyState >= 2) {
      try {
        const result = detector.detectForVideo(video, performance.now());
        const detected = result?.landmarks || [];
        setHands(detected.length);
        drawTrainingHands(detected);
        if (collectingRef.current && detected.length) {
          const features = makeTrainingFeatures(detected);
          const now = performance.now();
          if (features && now - lastCaptureRef.current >= 120) {
            lastCaptureRef.current = now;
            const sample = {
              label,
              hands: detected.length,
              features,
              timestamp: Date.now(),
            };
            samplesRef.current.push(sample);
            setSamples([...samplesRef.current]);
            if (samplesRef.current.filter((s) => s.label === label).length >= target) {
              collectingRef.current = false;
              setCollecting(false);
              setMessage(`${label}: target reached. Move to the next sign.`);
            }
          }
        }
      } catch (err) {
        console.error("Training detection error:", err);
      }
    }
    rafRef.current = requestAnimationFrame(labLoop);
  }

  function toggleCollection() {
    if (!running) {
      setMessage("Start the training camera first.");
      return;
    }
    const next = !collectingRef.current;
    collectingRef.current = next;
    setCollecting(next);
    setMessage(next ? `Collecting ${label}... keep the gesture steady.` : "Collection paused.");
  }

  function clearLabelSamples() {
    samplesRef.current = samplesRef.current.filter((s) => s.label !== label);
    setSamples([...samplesRef.current]);
    setMessage(`Cleared samples for ${label}.`);
  }

  function clearAllSamples() {
    samplesRef.current = [];
    setSamples([]);
    setMessage("All training samples cleared.");
  }

  function downloadJSON(filename, data) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportDataset() {
    if (!samples.length) {
      setMessage("No samples collected yet.");
      return;
    }
    downloadJSON("sign_training_dataset.json", {
      version: "2.0",
      feature_dimensions: [...new Set(samples.map((s) => s.features.length))],
      labels: [...new Set(samples.map((s) => s.label))],
      samples,
    });
    setMessage("Training dataset exported.");
  }

  function exportKNNModel() {
    if (!samples.length) {
      setMessage("Collect samples before building the model.");
      return;
    }
    const classes = [...new Set(samples.map((s) => s.label))];
    const featureCount = Math.max(...samples.map((s) => s.features.length));
    const featureNames = Array.from({ length: featureCount }, (_, i) => `feature_${i + 1}`);
    const modelSamples = samples.map((s) => ({ label: s.label, features: s.features }));
    downloadJSON("sign_model_training_v2.json", {
      model_type: "KNN",
      version: "2.0",
      n_neighbors: 5,
      classes,
      features: featureNames,
      samples: modelSamples,
      metadata: {
        generated_at: new Date().toISOString(),
        one_hand_features: 63,
        two_hand_features: 126,
        total_samples: modelSamples.length,
      },
    });
    setMessage("KNN model package exported. Keep the old model as a backup until this model is wired into recognition.");
  }

  const counts = TRAINING_LABELS.map((name) => ({
    name,
    count: samples.filter((s) => s.label === name).length,
  }));
  const currentCount = counts.find((x) => x.name === label)?.count || 0;

  if (!open) {
    return (
      <section className="card training-lab-card">
        <div className="section-heading-row">
          <div>
            <h2>🧪 AI Training Lab</h2>
            <p className="subtitle">Collect real camera landmark samples to improve sign recognition.</p>
          </div>
          <span className="live-chip">NEW</span>
        </div>
        <div className="training-lab-intro">
          <div><strong>63</strong><span>1-hand features</span></div>
          <div><strong>126</strong><span>2-hand features</span></div>
          <div><strong>20</strong><span>sign labels</span></div>
        </div>
        <button className="primary" onClick={openLab}>🧪 Open AI Training Lab</button>
      </section>
    );
  }

  return (
    <section className="card training-lab-card">
      <div className="section-heading-row">
        <div>
          <h2>🧪 AI Training Lab</h2>
          <p className="subtitle">Capture your own landmark dataset. The existing translator remains unchanged.</p>
        </div>
        <span className={`live-chip ${ready ? "ready-chip" : ""}`}>{ready ? "● READY" : "LOADING"}</span>
      </div>

      <div className="training-controls">
        <label>
          Sign label
          <select value={label} onChange={(e) => setLabel(e.target.value)} disabled={collecting}>
            {TRAINING_LABELS.map((item) => <option key={item}>{item}</option>)}
          </select>
        </label>
        <label>
          Target samples
          <input type="number" min="20" max="1000" value={target} onChange={(e) => setTarget(Math.max(20, Number(e.target.value) || 20))} disabled={collecting} />
        </label>
      </div>

      <div className="training-camera">
        <video ref={videoRef} autoPlay muted playsInline />
        <canvas ref={canvasRef} />
        {!running && <div className="training-camera-off">🧠<strong>Training Camera Off</strong><span>Start camera to collect landmarks</span></div>}
      </div>

      <div className="training-status">
        <strong>{label}</strong>
        <span>{currentCount} / {target} samples</span>
        <span>{hands} hand{hands === 1 ? "" : "s"} detected</span>
      </div>
      <div className="progress"><div style={{ width: `${Math.min(100, (currentCount / target) * 100)}%` }} /></div>
      <div className="training-message">💡 {message}</div>

      <div className="buttons">
        {!running ? <button className="primary" onClick={startLabCamera}>📷 Start Training Camera</button> : <button className="danger" onClick={stopLab}>⏹ Stop Training Camera</button>}
        <button className={`secondary ${collecting ? "active-toggle" : ""}`} onClick={toggleCollection}>{collecting ? "⏹ Stop Collecting" : "● Start Collecting"}</button>
        <button className="secondary" onClick={exportDataset}>📦 Export Dataset</button>
        <button className="secondary" onClick={exportKNNModel}>🧠 Build KNN Package</button>
        <button className="secondary" onClick={clearLabelSamples}>🗑 Clear This Sign</button>
        <button className="danger" onClick={clearAllSamples}>Reset Dataset</button>
      </div>

      <div className="training-table">
        {counts.map((item) => (
          <div className="training-row" key={item.name}>
            <span>{item.name}</span><strong>{item.count}</strong><div><i style={{ width: `${Math.min(100, (item.count / target) * 100)}%` }} /></div>
          </div>
        ))}
      </div>
      <p className="training-warning">⚠️ Collect samples under different angles, distances and lighting. For two-hand signs, keep both hands visible.</p>
    </section>
  );
}










