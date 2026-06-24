"""Class names, model paths, disease info, and performance metrics."""

MODEL_PATHS = {
    "Cattle": "models/cattle_model.pth",
    "Poultry": "models/poultry_model.pth",
    "Goat": "models/goat_model.pth",
}

DISPLAY_NAMES = {
    "foot_and_mouth": "Foot and Mouth Disease",
    "healthy": "Healthy",
    "ibk": "Infectious Bovine Keratoconjunctivitis (IBK)",
    "lumpy_skin": "Lumpy Skin Disease",
    "coccidiosis": "Coccidiosis",
    "newcastle": "Newcastle Disease",
    "salmonella": "Salmonella",
    "abscess_swelling": "Abscess / Swelling",
    "mastitis": "Mastitis",
    "pink_eye": "Pink Eye",
    "sore_mouth_orf": "Sore Mouth / ORF",
}

RISK_LEVELS = {
    "healthy": "Low",
    "foot_and_mouth": "High",
    "lumpy_skin": "High",
    "ibk": "Medium",
    "coccidiosis": "Medium",
    "newcastle": "High",
    "salmonella": "Medium",
    "abscess_swelling": "Medium",
    "mastitis": "Medium",
    "pink_eye": "Medium",
    "sore_mouth_orf": "Medium",
}

DISEASE_INFO = {
    "foot_and_mouth": {
        "description": "Highly contagious viral disease affecting cloven-hoofed animals. Causes painful blisters on mouth, feet, and udder.",
        "recommendation": "Isolate the animal immediately. Restrict movement on the farm. Contact a veterinarian for official diagnosis and control measures.",
        "animal": "Cattle",
        "signs": "Mouth blisters, excessive salivation, hoof lesions, lameness, fever",
        "risk": "High",
    },
    "healthy": {
        "description": "No visible disease indicators detected in the image analysis.",
        "recommendation": "Continue regular health monitoring, vaccination schedules, and biosecurity practices.",
        "animal": "All",
        "signs": "Normal appearance, alert behavior, good body condition",
        "risk": "Low",
    },
    "ibk": {
        "description": "Infectious eye disease (pinkeye) in cattle caused by bacteria, often spread by flies.",
        "recommendation": "Provide shade, reduce fly exposure, and consult a veterinarian for appropriate treatment.",
        "animal": "Cattle",
        "signs": "Eye redness, tears, swelling, cloudy cornea",
        "risk": "Medium",
    },
    "lumpy_skin": {
        "description": "Viral disease causing skin nodules, fever, and reduced productivity in cattle.",
        "recommendation": "Isolate affected animals. Implement vector control. Seek veterinary support immediately.",
        "animal": "Cattle",
        "signs": "Skin nodules, fever, weakness, reduced milk yield",
        "risk": "High",
    },
    "coccidiosis": {
        "description": "Parasitic intestinal disease common in poultry, especially young birds.",
        "recommendation": "Improve litter hygiene and ventilation. Consult a poultry specialist for management.",
        "animal": "Poultry",
        "signs": "Diarrhea, weakness, poor growth, dehydration",
        "risk": "Medium",
    },
    "newcastle": {
        "description": "Highly contagious viral disease of poultry with respiratory and nervous signs.",
        "recommendation": "Isolate affected flock. Report to authorities if required. Contact a veterinarian urgently.",
        "animal": "Poultry",
        "signs": "Respiratory signs, weakness, nervous signs, sudden death",
        "risk": "High",
    },
    "salmonella": {
        "description": "Bacterial infection causing diarrhea and reduced production in poultry.",
        "recommendation": "Improve sanitation and biosecurity. Consult a veterinarian for flock management.",
        "animal": "Poultry",
        "signs": "Diarrhea, weakness, reduced egg production",
        "risk": "Medium",
    },
    "abscess_swelling": {
        "description": "Localized swelling or abscess, possibly related to caseous lymphadenitis in goats.",
        "recommendation": "Avoid contact with discharge. Isolate if infectious cause suspected. Consult a veterinarian.",
        "animal": "Goat",
        "signs": "Swelling, lumps, abscess formation",
        "risk": "Medium",
    },
    "mastitis": {
        "description": "Inflammation of the udder affecting milk quality and animal welfare.",
        "recommendation": "Check udder and milk appearance. Maintain hygiene during milking. Consult a veterinarian.",
        "animal": "Goat",
        "signs": "Udder swelling, pain, abnormal milk, low production",
        "risk": "Medium",
    },
    "pink_eye": {
        "description": "Eye infection in goats causing redness, tearing, and discomfort.",
        "recommendation": "Keep the eye area clean. Reduce dust and irritants. Consult a veterinarian.",
        "animal": "Goat",
        "signs": "Red eye, tears, swelling, squinting",
        "risk": "Medium",
    },
    "sore_mouth_orf": {
        "description": "Contagious viral disease (orf) causing lesions around mouth and lips in goats.",
        "recommendation": "Handle with gloves. Isolate affected animals. Consult a veterinarian.",
        "animal": "Goat",
        "signs": "Mouth/lip lesions, scabs, reduced feeding",
        "risk": "Medium",
    },
}

KNOWLEDGE_BASE = [
    {
        "name": "Foot and Mouth Disease",
        "animal": "Cattle",
        "risk": "High",
        "signs": "Mouth blisters, excessive salivation, hoof lesions, lameness, fever",
        "advice": "Isolate animal and consult vet immediately.",
        "key": "foot_and_mouth",
    },
    {
        "name": "Infectious Bovine Keratoconjunctivitis (IBK)",
        "animal": "Cattle",
        "risk": "Medium",
        "signs": "Eye redness, tears, swelling, cloudy cornea",
        "advice": "Keep away from flies and consult vet.",
        "key": "ibk",
    },
    {
        "name": "Lumpy Skin Disease",
        "animal": "Cattle",
        "risk": "High",
        "signs": "Skin nodules, fever, weakness",
        "advice": "Isolate and consult vet immediately.",
        "key": "lumpy_skin",
    },
    {
        "name": "Coccidiosis",
        "animal": "Poultry",
        "risk": "Medium",
        "signs": "Diarrhea, weakness, poor growth",
        "advice": "Improve hygiene and consult poultry specialist.",
        "key": "coccidiosis",
    },
    {
        "name": "Newcastle Disease",
        "animal": "Poultry",
        "risk": "High",
        "signs": "Respiratory signs, weakness, nervous signs, sudden death",
        "advice": "Isolate birds and consult vet urgently.",
        "key": "newcastle",
    },
    {
        "name": "Salmonella",
        "animal": "Poultry",
        "risk": "Medium",
        "signs": "Diarrhea, weakness, reduced production",
        "advice": "Improve sanitation and consult vet.",
        "key": "salmonella",
    },
    {
        "name": "Abscess / Swelling",
        "animal": "Goat",
        "risk": "Medium",
        "signs": "Swelling, lumps, abscess",
        "advice": "Avoid contact with discharge and consult vet.",
        "key": "abscess_swelling",
    },
    {
        "name": "Mastitis",
        "animal": "Goat",
        "risk": "Medium",
        "signs": "Udder swelling, pain, low milk production",
        "advice": "Check udder/milk and consult vet.",
        "key": "mastitis",
    },
    {
        "name": "Pink Eye",
        "animal": "Goat",
        "risk": "Medium",
        "signs": "Red eye, tears, swelling",
        "advice": "Keep clean and consult vet.",
        "key": "pink_eye",
    },
    {
        "name": "Sore Mouth / ORF",
        "animal": "Goat",
        "risk": "Medium",
        "signs": "Mouth/lip lesions, scabs",
        "advice": "Handle carefully and consult vet.",
        "key": "sore_mouth_orf",
    },
    {
        "name": "Healthy",
        "animal": "All",
        "risk": "Low",
        "signs": "Normal behavior and appearance",
        "advice": "Maintain routine monitoring and biosecurity.",
        "key": "healthy",
    },
]

MODEL_PERFORMANCE = {
    "Cattle": {
        "overall_accuracy": 87,
        "status": "Strong",
        "num_classes": 4,
        "classes": [
            {"class": "Foot and Mouth", "precision": 0.79, "recall": 0.79, "f1": 0.79},
            {"class": "Healthy", "precision": 0.93, "recall": 0.87, "f1": 0.90},
            {"class": "IBK", "precision": 0.86, "recall": 1.00, "f1": 0.92},
            {"class": "Lumpy Skin", "precision": 0.83, "recall": 0.87, "f1": 0.85},
        ],
    },
    "Poultry": {
        "overall_accuracy": 92,
        "status": "Very Strong",
        "num_classes": 4,
        "classes": [
            {"class": "Coccidiosis", "precision": 0.99, "recall": 0.92, "f1": 0.96},
            {"class": "Healthy", "precision": 0.97, "recall": 0.89, "f1": 0.93},
            {"class": "Newcastle", "precision": 0.53, "recall": 0.98, "f1": 0.69},
            {"class": "Salmonella", "precision": 0.96, "recall": 0.93, "f1": 0.94},
        ],
    },
    "Goat": {
        "overall_accuracy": 65,
        "validation_accuracy": 72.41,
        "status": "Prototype",
        "num_classes": 5,
        "label_note": "Prototype visual screening model — limited dataset",
        "classes": [
            {"class": "Abscess / Swelling", "precision": 0.40, "recall": 0.80, "f1": 0.53},
            {"class": "Healthy", "precision": 0.91, "recall": 0.48, "f1": 0.62},
            {"class": "Mastitis", "precision": 0.50, "recall": 1.00, "f1": 0.67},
            {"class": "Pink Eye", "precision": 0.67, "recall": 0.91, "f1": 0.77},
            {"class": "Sore Mouth / ORF", "precision": 0.78, "recall": 0.50, "f1": 0.61},
        ],
    },
}

MODEL_SUMMARY = {
    "Cattle": {
        "accuracy": 87,
        "diseases": "Foot and Mouth, IBK, Lumpy Skin, Healthy",
        "status": "Strong",
        "icon": "🐄",
    },
    "Poultry": {
        "accuracy": 92,
        "diseases": "Coccidiosis, Newcastle, Salmonella, Healthy",
        "status": "Very Strong",
        "icon": "🐔",
    },
    "Goat": {
        "accuracy": 65,
        "diseases": "Abscess, Mastitis, Pink Eye, ORF, Healthy",
        "status": "Prototype",
        "icon": "🐐",
    },
}

SYMPTOM_OPTIONS = [
    "Fever",
    "Low appetite",
    "Low activity",
    "Skin lumps",
    "Mouth blisters",
    "Eye redness",
    "Eye cloudiness",
    "Diarrhea",
    "Weakness",
    "Swelling / abscess",
    "Udder swelling",
    "Low milk production",
    "Respiratory signs",
]
