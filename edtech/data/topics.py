"""Class 6-10 topic list (CBSE / Bihar Board scope) for the open-source fetchers and the chunk tagger.

Written by the AnuLM team from the subjects' topic names (topic names and syllabus facts are not
copyrighted; no book text is used). Each topic gives:
  subject  maths | science | social_science | english | hindi
  topic    short topic name (used as the chunk's topic tag)
  cls      class hint ("6-8", "9", "10", "6-10" ...)
  en       English Wikipedia article titles (Simple English uses the same titles when they exist;
           Hindi Wikipedia articles are found through the English article's language link)
  hi       Hindi Wikipedia titles fetched directly (Hindi grammar, Hindi literature, ...)
  kw       extra keywords (English and Hindi) for tagging chunks of other sources
"""
from __future__ import annotations

import re

T = []


def t(subject, topic, cls, en=(), hi=(), kw=()):
    T.append({"subject": subject, "topic": topic, "cls": cls, "en": list(en), "hi": list(hi), "kw": list(kw)})


# ------------------------------------------------------------------ maths
M = "maths"
t(M, "numbers and place value", "6", ["Natural number", "Integer", "Place value", "Indian numbering system",
  "Roman numerals", "Number line", "Negative number", "Hindu–Arabic numeral system", "0"],
  hi=["संख्या"], kw=["whole number", "place value", "predecessor", "successor", "lakh", "crore", "संख्या", "पूर्णांक"])
t(M, "factors and multiples", "6", ["Prime number", "Composite number", "Divisibility rule", "Greatest common divisor",
  "Least common multiple", "Divisor", "Multiple (mathematics)", "Sieve of Eratosthenes", "Parity (mathematics)"],
  kw=["factor", "multiple", "hcf", "lcm", "prime", "divisible", "गुणनखंड", "अभाज्य", "लघुत्तम", "महत्तम"])
t(M, "fractions and decimals", "6-7", ["Fraction", "Decimal", "Decimal separator", "Unit fraction",
  "Fraction", "Repeating decimal"], kw=["fraction", "numerator", "denominator",
  "decimal", "भिन्न", "दशमलव", "अंश", "हर"])
t(M, "integers", "6-7", ["Integer", "Additive inverse", "Absolute value"], kw=["integer", "negative", "पूर्णांक"])
t(M, "ratio, proportion and percentage", "6-8", ["Ratio", "Proportionality (mathematics)", "Percentage",
  "Interest", "Compound interest", "Discounts and allowances", "Profit (accounting)", "Unitary method"],
  kw=["ratio", "proportion", "percent", "profit", "loss", "interest", "discount", "अनुपात", "प्रतिशत", "लाभ",
      "हानि", "ब्याज"])
t(M, "exponents and powers", "7-8", ["Exponentiation", "Scientific notation", "Square number", "Square root",
  "Cube (algebra)", "Cube root", "Perfect square"], kw=["exponent", "power", "square root", "cube root",
  "घात", "वर्गमूल", "घनमूल"])
t(M, "algebra basics", "6-8", ["Algebra", "Variable (mathematics)", "Algebraic expression", "Equation",
  "Linear equation", "Monomial", "Coefficient", "Like terms", "Identity (mathematics)",
  "Distributive property", "Commutative property", "Associative property"],
  kw=["variable", "expression", "equation", "coefficient", "बीजगणित", "चर", "समीकरण", "व्यंजक"])
t(M, "polynomials and factorisation", "9-10", ["Polynomial", "Factorization", "Factorization of polynomials",
  "Remainder theorem", "Factor theorem", "Zero of a function", "Binomial", "Quadratic function"],
  kw=["polynomial", "factorise", "factorize", "zeroes", "बहुपद", "गुणनखंडन"])
t(M, "linear equations in two variables", "9-10", ["System of linear equations", "Linear equation",
  "Cramer's rule", "Linear equation"],
  kw=["simultaneous", "pair of linear equations", "रैखिक समीकरण"])
t(M, "quadratic equations", "10", ["Quadratic equation", "Quadratic formula", "Discriminant",
  "Completing the square"], kw=["quadratic", "discriminant", "द्विघात"])
t(M, "real numbers", "9-10", ["Real number", "Rational number", "Irrational number", "Fundamental theorem of arithmetic",
  "Euclidean algorithm", "Square root of 2", "Pi", "Nth root"], kw=["rational", "irrational", "euclid",
  "परिमेय", "अपरिमेय", "वास्तविक संख्या"])
t(M, "arithmetic progressions", "10", ["Arithmetic progression", "Sequence", "Series (mathematics)"],
  kw=["arithmetic progression", "common difference", "समांतर श्रेढ़ी"])
t(M, "coordinate geometry", "9-10", ["Cartesian coordinate system", "Euclidean distance", "Section formula",
  "Slope", "Graph of a function", "René Descartes"], kw=["coordinate", "abscissa", "ordinate", "quadrant",
  "निर्देशांक"])
t(M, "basic geometry", "6-7", ["Point (geometry)", "Line (geometry)", "Line segment", "Line (geometry)", "Angle", "Right angle", "Parallel (geometry)", "Perpendicular", "Transversal (geometry)",
  "Polygon", "Euclidean geometry", "Euclid's Elements"], kw=["angle", "line segment", "ray", "parallel",
  "perpendicular", "कोण", "रेखा", "समांतर"])
t(M, "triangles", "7-10", ["Triangle", "Congruence (geometry)", "Similarity (geometry)", "Pythagorean theorem",
  "Intercept theorem", "Equilateral triangle", "Isosceles triangle", "Right triangle", "Triangle inequality",
  "Sum of angles of a triangle", "Median (geometry)", "Altitude (triangle)"], kw=["triangle", "congruent",
  "similar", "pythagoras", "त्रिभुज", "सर्वांगसम", "समरूप"])
t(M, "quadrilaterals and polygons", "8-9", ["Quadrilateral", "Parallelogram", "Rectangle", "Square", "Rhombus",
  "Trapezoid", "Kite (geometry)", "Regular polygon"], kw=["quadrilateral", "parallelogram", "rhombus",
  "trapezium", "चतुर्भुज", "समांतर चतुर्भुज"])
t(M, "circles", "9-10", ["Circle", "Chord (geometry)", "Tangent", "Arc (geometry)", "Circumference",
  "Circular sector", "Circular segment", "Inscribed angle", "Tangent lines to circles"],
  kw=["circle", "chord", "tangent", "radius", "diameter", "वृत्त", "जीवा", "स्पर्श रेखा", "त्रिज्या"])
t(M, "constructions and symmetry", "6-9", ["Straightedge and compass construction", "Symmetry",
  "Reflection symmetry", "Rotational symmetry", "Compass (drawing tool)", "Bisection"],
  kw=["symmetry", "construction", "compass", "सममिति", "रचना"])
t(M, "mensuration", "6-10", ["Perimeter", "Area", "Volume", "Surface area", "Cube", "Cuboid", "Cylinder", "Cone",
  "Sphere", "Sphere", "Prism (geometry)", "Pyramid (geometry)", "Heron's formula",
  "Area of a circle", "Frustum"], kw=["area", "perimeter", "volume", "surface area", "क्षेत्रफल", "परिमाप",
  "आयतन", "पृष्ठीय क्षेत्रफल"])
t(M, "trigonometry", "10", ["Trigonometry", "Trigonometric functions", "Pythagorean trigonometric identity",
  "List of trigonometric identities", "Trigonometry", "Sine and cosine",
  "Aryabhata"], kw=["trigonometr", "sine", "cosine", "tangent ratio", "elevation", "depression",
  "त्रिकोणमिति"])
t(M, "statistics and data", "6-10", ["Statistics", "Data", "Mean", "Arithmetic mean", "Median", "Mode (statistics)",
  "Frequency distribution", "Bar chart", "Histogram", "Pie chart", "Pictogram", "Tally marks", "Frequency (statistics)"],
  kw=["mean", "median", "mode", "frequency", "bar graph", "histogram", "माध्य", "माध्यक", "बहुलक", "आँकड़े"])
t(M, "probability", "9-10", ["Probability", "Dice", "Coin flipping", "Playing card", "Event (probability theory)",
  "Outcome (probability)"], kw=["probability", "dice", "coin", "प्रायिकता"])
t(M, "indian mathematicians", "6-10", ["Indian mathematics", "Aryabhata", "Brahmagupta", "Bhaskara II",
  "Srinivasa Ramanujan", "Baudhayana sutras", "Shakuntala Devi"], kw=["ramanujan", "aryabhata", "आर्यभट"])

# ------------------------------------------------------------------ science
S = "science"
t(S, "food and nutrition", "6-7", ["Food", "Nutrient", "Carbohydrate", "Protein", "Fat", "Vitamin",
  "Dietary mineral", "Dietary fiber", "Healthy diet", "Malnutrition",
  "Kwashiorkor", "Scurvy", "Rickets", "Goitre", "Starch", "Iodine test"],
  kw=["nutrient", "vitamin", "protein", "carbohydrate", "deficiency", "पोषक", "विटामिन", "प्रोटीन"])
t(S, "fibre to fabric", "6-7", ["Fiber", "Cotton", "Jute", "Wool", "Silk", "Sericulture", "Bombyx mori",
  "Spinning (textiles)", "Weaving", "Synthetic fiber", "Nylon", "Polyester", "Rayon", "Acrylic fiber"],
  kw=["fibre", "fiber", "fabric", "yarn", "रेशा", "कपास", "ऊन", "रेशम"])
t(S, "separation of substances", "6-9", ["Separation process", "Filtration", "Evaporation", "Condensation",
  "Sedimentation", "Decantation", "Sieve", "Winnowing", "Threshing", "Distillation", "Fractional distillation",
  "Chromatography", "Crystallization", "Centrifugation", "Sublimation (phase transition)", "Separating funnel"],
  kw=["filtration", "evaporation", "sedimentation", "distillation", "छानना", "वाष्पन", "आसवन"])
t(S, "plants", "6-7", ["Plant", "Leaf", "Root", "Plant stem", "Flower", "Seed", "Germination", "Taproot",
  "Root", "Leaf", "Shrub", "Herbaceous plant",
  "Tree", "Climbing plant"], kw=["leaf", "root", "stem", "flower", "पत्ती", "जड़", "तना", "फूल"])
t(S, "nutrition in plants", "7-10", ["Photosynthesis", "Chlorophyll", "Autotroph", "Heterotroph", "Parasitism",
  "Saprotrophic nutrition", "Carnivorous plant", "Cuscuta", "Lichen",
  "Stoma", "Symbiosis", "Root nodule", "Rhizobium"], kw=["photosynthesis", "chlorophyll", "autotroph",
  "प्रकाश संश्लेषण", "स्वपोषी"])
t(S, "nutrition and digestion in animals", "7-10", ["Human digestive system", "Digestion", "Human tooth",
  "Saliva", "Stomach", "Small intestine", "Large intestine", "Liver", "Pancreas", "Enzyme", "Amoeba",
  "Ruminant", "Gastric acid" , "Bile", "Diarrhea", "Oral rehydration therapy"],
  kw=["digestion", "stomach", "intestine", "saliva", "enzyme", "पाचन", "आमाशय", "आंत"])
t(S, "body movements", "6", ["Animal locomotion", "Human skeleton", "Skeleton", "Joint", "Ball-and-socket joint",
  "Hinge joint", "Muscle", "Cartilage", "Rib cage", "Vertebral column", "Earthworm", "Snail" , "Cockroach"],
  kw=["skeleton", "joint", "bone", "muscle", "कंकाल", "जोड़", "हड्डी", "पेशी"])
t(S, "living things and habitats", "6", ["Habitat", "Adaptation", "Organism", "Life", "Biotic component",
  "Abiotic component", "Desert", "Aquatic plant", "Camel", "Cactus", "Hibernation"],
  kw=["habitat", "adaptation", "living", "आवास", "अनुकूलन", "सजीव"])
t(S, "electricity and circuits", "6-10", ["Electric current", "Electrical network",
  "Electric battery", "Electrical conductor", "Insulator (electricity)", "Switch", "Incandescent light bulb",
  "Ohm's law", "Electrical resistance and conductance", "Electrical resistivity and conductivity",
  "Series and parallel circuits", "Joule heating", "Electric power", "Fuse (electrical)", "Voltage",
  "Electric potential", "Ammeter", "Voltmeter", "Electric charge", "Short circuit", "Ground (electricity)",
  "Electric heating", "Kilowatt-hour"], kw=["current", "circuit", "resistance", "voltage", "ohm", "विद्युत",
  "धारा", "प्रतिरोध", "परिपथ"])
t(S, "magnets and magnetism", "6-10", ["Magnet", "Magnetism", "Compass", "Magnetic field", "Electromagnet",
  "Solenoid", "Electric motor", "Electromagnetic induction", "Electric generator", "Fleming's left-hand rule for motors",
  "Right-hand rule", "Alternating current", "Direct current", "Earth's magnetic field",
  "Michael Faraday", "Hans Christian Ørsted"], kw=["magnet", "magnetic", "electromagnet", "चुंबक", "चुम्बक"])
t(S, "light", "6-10", ["Light", "Shadow", "Reflection (physics)", "Mirror", "Plane mirror", "Curved mirror",
  "Refraction", "Snell's law", "Refractive index", "Lens", "Focal length", "Optical power", "Prism",
  "Dispersion (optics)", "Rainbow", "Rayleigh scattering", "Total internal reflection", "Pinhole camera",
  "Kaleidoscope", "Periscope", "Transparency and translucency", "Opacity (optics)", "Light",
  "Atmospheric refraction", "Scintillation (astronomy)", "Tyndall effect"],
  kw=["mirror", "lens", "reflection", "refraction", "light", "प्रकाश", "दर्पण", "लेंस", "परावर्तन", "अपवर्तन"])
t(S, "human eye and vision", "10", ["Human eye", "Eye", "Retina", "Pupil", "Myopia", "Hyperopia", "Presbyopia",
  "Cataract", "Color blindness", "Accommodation (vertebrate eye)", "Braille", "Visual impairment"],
  kw=["eye", "retina", "myopia", "vision", "नेत्र", "आँख", "दृष्टि"])
t(S, "measurement and motion", "6-9", ["Measurement", "International System of Units", "Metre", "Kilogram",
  "Second", "Units of measurement", "Motion", "Speed", "Velocity", "Acceleration", "Distance", "Displacement (geometry)",
  "Linear motion", "Circular motion", "Oscillation",
  "Pendulum", "Odometer", "Speedometer", "Equations of motion", "Clock", "Sundial", "Hourglass"],
  kw=["speed", "velocity", "acceleration", "distance", "motion", "measure", "गति", "वेग", "त्वरण", "चाल", "मापन"])
t(S, "force and laws of motion", "8-9", ["Force", "Newton's laws of motion", "Inertia", "Momentum", "Friction",
  "Pressure", "Atmospheric pressure", "Contact force", "Fundamental interaction",
  "Gravity", "Newton's law of universal gravitation", "Free fall", "Mass", "Weight", "Buoyancy",
  "Archimedes' principle", "Density", "Relative density", "Isaac Newton", "Lubricant", "Ball bearing",
  "Drag (physics)", "Thrust"], kw=["force", "newton", "friction", "pressure", "gravity", "buoyancy", "बल",
  "घर्षण", "दाब", "गुरुत्वाकर्षण", "जड़त्व", "संवेग", "उत्प्लावन"])
t(S, "work and energy", "9", ["Work (physics)", "Energy", "Kinetic energy", "Potential energy",
  "Conservation of energy", "Power (physics)", "Watt", "Joule", "Simple machine", "Lever", "Pulley",
  "Inclined plane"], kw=["work", "energy", "power", "kinetic", "potential", "कार्य", "ऊर्जा", "शक्ति"])
t(S, "sound", "8-9", ["Sound", "Vibration", "Frequency", "Amplitude", "Wavelength", "Pitch (music)", "Loudness",
  "Hearing range", "Ear", "Noise pollution", "Echo", "Sonar", "Ultrasound", "Wave", "Longitudinal wave",
  "Transverse wave", "Speed of sound", "Larynx", "Infrasound", "Reverberation"],
  kw=["sound", "vibration", "frequency", "echo", "wave", "ध्वनि", "कंपन", "आवृत्ति", "तरंग", "प्रतिध्वनि"])
t(S, "heat and temperature", "7", ["Heat", "Temperature", "Thermometer", "Medical thermometer",
  "Thermal conduction", "Convection", "Thermal radiation", "Sea breeze", "Celsius", "Fahrenheit",
  "Thermal insulation", "Sea breeze"],
  kw=["heat", "temperature", "conduction", "convection", "radiation", "ऊष्मा", "ताप", "तापमापी", "चालन", "संवहन"])
t(S, "air, water and weather", "6-7", ["Atmosphere of Earth", "Air", "Oxygen", "Carbon dioxide", "Nitrogen",
  "Water", "Water cycle", "Rain", "Groundwater", "Water table", "Aquifer", "Water scarcity", "Rainwater harvesting",
  "Weather", "Climate", "Monsoon", "Wind", "Tropical cyclone", "Thunderstorm", "Flood", "Drought", "Humidity",
  "Atmospheric pressure", "Tornado", "Well"],
  kw=["air", "water", "rain", "weather", "climate", "cyclone", "वायु", "जल", "वर्षा", "मौसम", "जलवायु", "चक्रवात"])
t(S, "acids, bases and salts", "7-10", ["Acid", "Base (chemistry)", "PH", "PH indicator", "Litmus",
  "Universal indicator", "Phenolphthalein", "Methyl orange", "Neutralization (chemistry)", "Salt (chemistry)",
  "Sodium chloride", "Sodium hydroxide", "Calcium hypochlorite", "Sodium bicarbonate", "Sodium carbonate",
  "Plaster", "Water of crystallization", "Antacid", "Hydrochloric acid",
  "Sulfuric acid", "Turmeric"], kw=["acid", "base", "alkali", "salt", "indicator", "litmus", "ph ", "अम्ल",
  "क्षार", "लवण", "सूचक"])
t(S, "physical and chemical changes", "7", ["Physical change", "Chemical change", "Chemical reaction", "Rust",
  "Corrosion", "Galvanization", "Combustion", "Crystallization"],
  kw=["physical change", "chemical change", "rust", "भौतिक परिवर्तन", "रासायनिक परिवर्तन", "जंग"])
t(S, "soil", "7", ["Soil", "Soil horizon", "Humus", "Soil erosion", "Clay", "Loam", "Sand", "Weathering",
  "Soil fertility"], kw=["soil", "humus", "erosion", "मृदा", "मिट्टी", "अपरदन"])
t(S, "respiration and circulation", "7-10", ["Respiration (physiology)", "Cellular respiration",
  "Breathing", "Respiratory system", "Lung", "Anaerobic respiration", "Fermentation", "Circulatory system",
  "Blood", "Heart", "Blood vessel", "Artery", "Vein", "Capillary", "Hemoglobin", "Red blood cell",
  "White blood cell", "Platelet", "Blood pressure", "Pulse", "Stethoscope", "Lymphatic system", "Lymph",
  "Gills", "Trachea"], kw=["respiration", "breathing", "lung", "blood", "heart", "श्वसन", "रक्त", "हृदय",
  "फेफड़े"])
t(S, "excretion and transport in plants", "7-10", ["Excretion", "Excretory system", "Kidney", "Nephron",
  "Urine", "Hemodialysis", "Xylem", "Phloem", "Transpiration", "Vascular tissue",
  "Root hair"], kw=["excretion", "kidney", "xylem", "phloem", "transpiration", "उत्सर्जन", "वृक्क",
  "जाइलम", "फ्लोएम", "वाष्पोत्सर्जन"])
t(S, "reproduction", "7-10", ["Reproduction", "Asexual reproduction", "Sexual reproduction",
  "Plant reproduction", "Pollination", "Fertilisation", "Seed dispersal", "Vegetative reproduction", "Budding",
  "Fission (biology)", "Spore", "Regeneration (biology)", "Fragmentation (reproduction)", "Grafting",
  "Hydra (genus)", "Metamorphosis", "Zygote", "Embryo", "Gamete", "Menstrual cycle",
  "Birth control", "Sexually transmitted infection", "Cloning", "Oviparity", "Viviparity"],
  kw=["reproduction", "pollination", "fertilisation", "fertilization", "जनन", "प्रजनन", "परागण", "निषेचन"])
t(S, "adolescence and hormones", "8", ["Puberty", "Adolescence", "Hormone", "Endocrine system",
  "Thyroid", "Pituitary gland", "Adrenal gland", "Insulin", "Diabetes", "Testosterone", "Estrogen",
  "Sex-determination system", "Hygiene"],
  kw=["puberty", "adolescence", "hormone", "किशोरावस्था", "हार्मोन", "यौवनारंभ"])
t(S, "control and coordination", "10", ["Nervous system", "Neuron", "Reflex arc", "Reflex", "Brain",
  "Spinal cord", "Synapse", "Phototropism", "Gravitropism", "Plant hormone", "Auxin", "Gibberellin",
  "Cytokinin", "Abscisic acid", "Mimosa pudica", "Tropism"],
  kw=["nervous", "neuron", "reflex", "brain", "tropism", "तंत्रिका", "मस्तिष्क", "प्रतिवर्ती"])
t(S, "heredity and evolution", "10", ["Heredity", "Gregor Mendel", "Mendelian inheritance", "Dominance (genetics)",
  "Gene", "Chromosome", "DNA", "Genetic variation", "Natural selection",
  "Evolution", "Fossil", "Homology (biology)", "Convergent evolution",
  "Charles Darwin", "Speciation", "Phenotype", "Genotype"],
  kw=["heredity", "mendel", "gene", "chromosome", "evolution", "आनुवंशिकता", "वंशागति", "जीन", "विकास"])
t(S, "forests, conservation and biodiversity", "7-8", ["Forest", "Deforestation", "Wildlife conservation",
  "Biodiversity", "Endangered species", "Extinction", "National park", "Biosphere reserve", "Wildlife sanctuary",
  "Project Tiger", "IUCN Red List", "Afforestation", "Reforestation", "Flora",
  "Fauna", "Endemism", "Animal migration", "Chipko movement",
  "Satpura National Park", "Pachmarhi Biosphere Reserve", "Valmiki National Park"],
  kw=["forest", "biodiversity", "conservation", "wildlife", "endangered", "वन", "जैव विविधता", "संरक्षण"])
t(S, "crop production and management", "8", ["Crop", "Agriculture", "Irrigation", "Fertilizer", "Manure",
  "Pesticide", "Kharif crop", "Rabi crop", "Plough", "Sowing", "Harvest", "Weed", "Granary", "Animal husbandry",
  "Poultry farming", "Fishery", "Beekeeping", "Crop rotation", "Intercropping", "Drip irrigation",
  "Irrigation sprinkler", "Green Revolution", "Mixed farming",
  "Organic farming"], kw=["crop", "irrigation", "fertiliser", "fertilizer", "manure", "harvest", "फसल",
  "सिंचाई", "उर्वरक", "खाद", "कृषि"])
t(S, "microorganisms", "8", ["Microorganism", "Bacteria", "Virus", "Fungus", "Algae", "Protozoa", "Yeast",
  "Lactobacillus", "Vaccine", "Antibiotic", "Penicillin", "Alexander Fleming", "Edward Jenner",
  "Louis Pasteur", "Food preservation", "Pasteurization", "Nitrogen cycle", "Nitrogen fixation",
  "Infection", "Malaria", "Tuberculosis", "Cholera", "Typhoid fever", "Dengue fever", "Polio",
  "Chickenpox", "Measles", "Hepatitis", "Anthrax", "Foot-and-mouth disease", "Food poisoning"],
  kw=["microorganism", "microbe", "bacteria", "virus", "fungi", "vaccine", "सूक्ष्मजीव", "जीवाणु", "विषाणु",
      "कवक", "टीका"])
t(S, "health and disease", "9", ["Health", "Disease", "Immunization", "Immune system", "Infection", "Non-communicable disease", "HIV/AIDS", "Hygiene",
  "Sanitation", "Mosquito", "Antibody"], kw=["health", "disease", "immunity", "स्वास्थ्य", "रोग", "प्रतिरक्षा"])
t(S, "materials: metals, non-metals, plastics", "6-10", ["Metal", "Nonmetal", "Metalloid", "Reactivity series",
  "Ductility", "Ductility", "Metal", "Ionic bonding",
  "Covalent bond", "Metallurgy", "Ore", "Mineral", "Alloy", "Steel", "Brass", "Bronze", "Solder", "Amalgam (chemistry)",
  "Plastic", "Thermoplastic", "Thermosetting polymer", "Polymer", "Biodegradation", "Polyethylene", "Bakelite", "Melamine resin", "Aluminium", "Copper", "Iron", "Gold", "Silver", "Zinc",
  "Sodium", "Magnesium", "Sulfur", "Phosphorus", "Electrolysis", "Electroplating", "Refining (metallurgy)",
  "Roasting (metallurgy)", "Calcination", "Thermite"],
  kw=["metal", "non-metal", "nonmetal", "alloy", "plastic", "ore", "धातु", "अधातु", "मिश्रधातु", "अयस्क"])
t(S, "fuels and combustion", "8", ["Coal", "Petroleum", "Natural gas", "Fossil fuel", "Combustion", "Fire",
  "Flame", "Fuel", "Heat of combustion", "Fire extinguisher", "Compressed natural gas", "Liquefied petroleum gas",
  "Coke (fuel)", "Coal tar", "Kerosene", "Autoignition temperature"],
  kw=["coal", "petroleum", "fuel", "combustion", "flame", "कोयला", "पेट्रोलियम", "ईंधन", "दहन", "ज्वाला"])
t(S, "cell", "8-9", ["Cell (biology)", "Cell membrane", "Cell wall", "Cell nucleus", "Cytoplasm", "Chloroplast",
  "Mitochondrion", "Vacuole", "Ribosome", "Endoplasmic reticulum", "Golgi apparatus", "Lysosome", "Plastid",
  "Prokaryote", "Eukaryote", "Unicellular organism", "Multicellular organism", "Robert Hooke", "Microscope",
  "Osmosis", "Diffusion", "Cell division", "Mitosis", "Meiosis"],
  kw=["cell", "nucleus", "membrane", "organelle", "कोशिका", "केंद्रक", "झिल्ली"])
t(S, "tissues", "9", ["Tissue (biology)", "Meristem", "Parenchyma", "Collenchyma", "Sclerenchyma", "Epithelium",
  "Connective tissue", "Muscle tissue", "Nervous tissue", "Ground tissue", "Bone", "Tendon", "Ligament",
  "Adipose tissue"], kw=["tissue", "meristem", "epithelial", "ऊतक", "विभज्योतक"])
t(S, "diversity of living organisms", "9", ["Biological classification", "Kingdom (biology)", "Taxonomy (biology)",
  "Binomial nomenclature", "Carl Linnaeus", "Vertebrate", "Invertebrate", "Mammal", "Bird", "Reptile", "Amphibian",
  "Fish", "Arthropod", "Mollusca", "Annelid", "Cnidaria", "Sponge", "Echinoderm", "Platyhelminthes", "Nematode",
  "Chordate", "Gymnosperm", "Flowering plant", "Fern", "Bryophyte", "Thallophyte", "Monera", "Protist",
  "Robert Whittaker", "Species"], kw=["classification", "kingdom", "phylum", "vertebrate", "species", "वर्गीकरण",
  "जगत", "कशेरुकी", "प्रजाति"])
t(S, "matter and its states", "9", ["Matter", "State of matter", "Solid", "Liquid", "Gas", "Plasma (physics)",
  "Boiling point", "Melting point", "Latent heat", "Diffusion", "Evaporation", "Kelvin", "Brownian motion",
  "Kinetic theory of gases", "Dry ice", "Freezing"],
  kw=["matter", "solid", "liquid", "gas", "boiling", "melting", "द्रव्य", "पदार्थ", "ठोस", "द्रव", "गैस", "क्वथनांक",
      "गलनांक"])
t(S, "mixtures and solutions", "9", ["Mixture", "Solution (chemistry)", "Suspension (chemistry)", "Colloid",
  "Homogeneous and heterogeneous mixtures", "Solubility", "Concentration", "Saturation (chemistry)", "Chemical element", "Chemical compound", "Chemical substance", "Emulsion", "Aerosol"], kw=["mixture", "solution", "colloid", "suspension", "solute",
  "solvent", "मिश्रण", "विलयन", "कोलाइड", "निलंबन"])
t(S, "atoms and molecules", "9", ["Atom", "Molecule", "Law of conservation of mass", "Law of definite proportions",
  "John Dalton", "Atomic theory", "Atomic mass", "Molar mass", "Mole (unit)", "Avogadro constant", "Valence (chemistry)",
  "Chemical formula", "Ion", "Polyatomic ion", "Antoine Lavoisier", "Chemical symbol"],
  kw=["atom", "molecule", "mole", "valency", "formula", "परमाणु", "अणु", "संयोजकता", "मोल"])
t(S, "structure of the atom", "9", ["Electron", "Proton", "Neutron", "Atomic nucleus", "Bohr model",
  "Rutherford model", "Plum pudding model", "Geiger–Marsden experiments", "Isotope", "Isobar (nuclide)",
  "Atomic number", "Mass number", "Electron configuration", "Electron shell", "Valence electron",
  "J. J. Thomson", "Ernest Rutherford", "Niels Bohr", "James Chadwick", "Cathode ray"],
  kw=["electron", "proton", "neutron", "nucleus", "isotope", "इलेक्ट्रॉन", "प्रोटॉन", "न्यूट्रॉन", "नाभिक",
      "समस्थानिक"])
t(S, "chemical reactions and equations", "10", ["Chemical equation", "Chemical reaction", "Chemical synthesis", "Chemical decomposition", "Single displacement reaction",
  "Salt metathesis reaction", "Redox", "Precipitation (chemistry)", "Exothermic reaction", "Endothermic process",
  "Rancidification", "Oxidizing agent", "Reducing agent", "Thermal decomposition", "Photochemistry", "Calcium oxide", "Calcium hydroxide", "Calcium carbonate"],
  kw=["reaction", "equation", "oxidation", "reduction", "displacement", "precipitate", "अभिक्रिया", "समीकरण",
      "ऑक्सीकरण", "अपचयन"])
t(S, "carbon and its compounds", "10", ["Carbon", "Allotropes of carbon", "Diamond", "Graphite", "Fullerene",
  "Hydrocarbon", "Alkane", "Alkene", "Alkyne", "Homologous series", "Functional group", "Ethanol", "Acetic acid",
  "Ester", "Soap", "Detergent", "Saponification", "Micelle", "Catenation", "Methane", "Ethane" , "Isomer",
  "Hard water", "Organic compound", "Benzene", "Hydrogenation"],
  kw=["carbon", "hydrocarbon", "alkane", "ethanol", "soap", "detergent", "कार्बन", "हाइड्रोकार्बन", "साबुन"])
t(S, "periodic classification of elements", "10", ["Periodic table", "Döbereiner's triads", "Newlands' law of octaves",
  "Dmitri Mendeleev", "Mendeleev's predicted elements", "Periodic trends", "Group (periodic table)",
  "Period (periodic table)", "Noble gas", "Alkali metal", "Halogen", "Atomic radius", "Electronegativity",
  "Henry Moseley"], kw=["periodic table", "mendeleev", "group", "period", "आवर्त सारणी", "मेंडेलीफ"])
t(S, "life processes", "10", ["Life", "Metabolism", "Nutrition", "Holozoic nutrition", "Autotroph", "Paramecium", "Intestinal villus", "Peristalsis",
  "Adenosine triphosphate", "Glycolysis", "Lactic acid fermentation", "Pulmonary alveolus",
  "Thoracic diaphragm", "Guard cell", "Root pressure"],
  kw=["life process", "nutrition", "metabolism", "जैव प्रक्रम", "पोषण", "उपापचय"])
t(S, "our environment", "10", ["Natural environment", "Ecosystem", "Food chain",
  "Food web", "Decomposer", "Trophic level", "Biomagnification", "Ozone layer", "Ozone depletion",
  "Chlorofluorocarbon", "Waste management", "Recycling", "Biodegradable waste", "Compost", "Vermicompost",
  "Landfill", "Primary producers", "Consumer (food chain)", "Ecological pyramid", "Montreal Protocol"], kw=["ecosystem", "food chain", "ozone", "waste",
  "पारितंत्र", "आहार श्रृंखला", "ओज़ोन", "अपशिष्ट"])
t(S, "pollution and climate", "8-10", ["Pollution", "Air pollution", "Water pollution", "Soil contamination", "Acid rain", "Global warming", "Greenhouse effect", "Climate change",
  "Smog", "Particulates", "Ganga Action Plan", "Namami Gange Programme", "Drinking water", "Water purification", "Water chlorination", "Sewage",
  "Sewage treatment", "Septic tank", "Composting toilet", "Open defecation",
  "Taj Mahal"], kw=["pollution", "pollutant", "greenhouse", "global warming", "sewage", "प्रदूषण", "ग्रीनहाउस",
  "वैश्विक ऊष्मन", "अम्ल वर्षा", "मलजल"])
t(S, "sources of energy and natural resources", "8-10", ["Renewable energy", "Non-renewable resource",
  "Solar energy", "Solar cell", "Solar cooker", "Wind power", "Hydroelectricity", "Biogas", "Biomass",
  "Nuclear power", "Nuclear fission", "Nuclear fusion", "Geothermal energy", "Tidal power", "Wave power",
  "Natural resource", "Natural resource management", "Dam", "Sustainable development", "Charcoal",
  "Ocean thermal energy conversion", "Watershed management", "Johad", "Kuhl", "Tehri Dam", "Sardar Sarovar Dam"],
  kw=["energy", "solar", "renewable", "biogas", "resource", "ऊर्जा", "सौर", "नवीकरणीय", "संसाधन"])
t(S, "static electricity, lightning and earthquakes", "8", ["Static electricity", "Lightning", "Lightning rod",
  "Electroscope", "Earthquake", "Richter magnitude scale", "Seismometer", "Plate tectonics", "Seismic hazard", "Triboelectric effect"], kw=["lightning", "earthquake", "charge", "तड़ित",
  "भूकंप", "आवेश"])
t(S, "stars and the solar system", "6-8", ["Star", "Constellation", "Solar System", "Sun", "Moon", "Lunar phase",
  "Planet", "Mercury (planet)", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto",
  "Dwarf planet", "Natural satellite", "Artificial satellite", "Comet", "Meteoroid", "Asteroid", "Asteroid belt",
  "Galaxy", "Milky Way", "Big Dipper", "Ursa Major", "Orion (constellation)", "Polaris", "Eclipse",
  "Solar eclipse", "Lunar eclipse", "Light-year", "Indian Space Research Organisation", "Chandrayaan-3",
  "Aryabhata (satellite)", "Mars Orbiter Mission", "Kalpana Chawla",
  "Telescope", "Orbit"], kw=["planet", "star", "moon", "solar system", "orbit", "grah", "ग्रह", "तारा", "चंद्रमा",
  "सौर मंडल", "उपग्रह", "नक्षत्र"])
t(S, "scientists and inventions", "6-10", ["C. V. Raman", "Raman scattering", "Jagadish Chandra Bose",
  "A. P. J. Abdul Kalam", "Homi J. Bhabha", "Vikram Sarabhai", "Albert Einstein", "Marie Curie", "Galileo Galilei",
  "Archimedes", "Thomas Edison", "Scientific method", "Science", "Experiment", "Hypothesis"],
  kw=["scientist", "experiment", "वैज्ञानिक", "प्रयोग"])

# ------------------------------------------------------------------ social science
SS = "social_science"
t(SS, "history: early societies", "6", ["Prehistory", "Stone Age", "Paleolithic", "Neolithic", "Bhimbetka rock shelters",
  "Mehrgarh", "Indus Valley Civilisation", "Harappa", "Mohenjo-daro", "Lothal", "Dholavira", "Mohenjo-daro", "Hunter-gatherer", "Domestication", "Chalcolithic",
  "Burzahom archaeological site", "Inamgaon"], kw=["harappa", "harappan", "stone age", "हड़प्पा", "पाषाण",
  "सिंधु घाटी"])
t(SS, "history: vedic age, kingdoms and religions", "6", ["Vedic period", "Vedas", "Rigveda", "Varna (Hinduism)",
  "Megalith", "Mahajanapadas", "Magadha", "Vajji", "Vaishali (ancient city)", "Pataliputra", "Rajgir",
  "Bimbisara", "Ajatashatru", "Buddhism", "The Buddha", "Jainism", "Mahavira", "Upanishads", "Sangha (Buddhism)",
  "Vihara", "Bodh Gaya", "Sarnath", "Panini"], kw=["vedic", "veda", "mahajanapada", "magadha", "buddha",
  "jain", "वैदिक", "वेद", "महाजनपद", "मगध", "बुद्ध", "जैन"])
t(SS, "history: empires (maurya to gupta)", "6", ["Maurya Empire", "Chandragupta Maurya", "Ashoka",
  "Edicts of Ashoka", "Chanakya", "Arthashastra", "Megasthenes", "Kushan Empire", "Kanishka", "Satavahana dynasty",
  "Gupta Empire", "Chandragupta II", "Samudragupta", "Harsha", "Xuanzang", "Faxian", "Pallava dynasty",
  "Chalukya dynasty", "Sangam literature", "Silk Road", "Nalanda mahavihara", "Ajanta Caves", "Sanchi",
  "Iron pillar of Delhi", "Kalidasa", "Lion Capital of Ashoka", "Ashoka Chakra"],
  kw=["maurya", "ashoka", "gupta", "harsha", "मौर्य", "अशोक", "गुप्त", "हर्ष"])
t(SS, "history: medieval india", "7", ["Medieval India", "Rajput", "Chola dynasty", "Rajendra Chola I",
  "Brihadisvara Temple, Thanjavur", "Delhi Sultanate", "Qutb Minar", "Alauddin Khalji", "Muhammad bin Tughluq",
  "Mughal Empire", "Babur", "Humayun", "Akbar", "Jahangir", "Shah Jahan", "Aurangzeb", "Taj Mahal", "Red Fort",
  "Sher Shah Suri", "Vijayanagara Empire", "Krishnadevaraya", "Hampi", "Bhakti movement", "Sufism", "Kabir",
  "Guru Nanak", "Mirabai", "Tulsidas", "Surdas", "Basava", "Maratha Empire", "Shivaji", "Ahom kingdom",
  "Gond people", "Ain-i-Akbari", "Mansabdari system", "Vikramashila"],
  kw=["sultan", "mughal", "akbar", "bhakti", "sufi", "सल्तनत", "मुग़ल", "मुगल", "अकबर", "भक्ति", "सूफ़ी"])
t(SS, "history: colonial india", "8", ["East India Company", "Battle of Plassey", "Battle of Buxar",
  "Company rule in India", "Permanent Settlement", "Ryotwari", "Mahalwari", "Indigo revolt", "Champaran Satyagraha",
  "Adivasi", "Birsa Munda", "Santhal rebellion", "Indian Rebellion of 1857", "Rani Lakshmibai", "Kunwar Singh",
  "Bahadur Shah Zafar", "Tantia Tope", "British Raj", "Doctrine of lapse", "Subsidiary alliance",
  "Raja Ram Mohan Roy", "Brahmo Samaj", "Ishwar Chandra Vidyasagar", "Jyotirao Phule", "Savitribai Phule",
  "Sati (practice)", "Arya Samaj", "Swami Vivekananda", "Sir Syed Ahmad Khan", "Caste system in India",
  "B. R. Ambedkar", "Pandita Ramabai", "Textile industry in India", "Wootz steel",
  "English Education Act 1835"],
  kw=["company", "british", "colonial", "revolt", "1857", "reform", "कंपनी", "अंग्रेज़", "अंग्रेज", "विद्रोह"])
t(SS, "history: national movement", "8-10", ["Indian independence movement", "Indian National Congress",
  "Partition of Bengal (1905)", "Swadeshi movement", "All-India Muslim League",
  "Jallianwala Bagh massacre", "Rowlatt Act", "Non-cooperation movement", "Khilafat movement", "Chauri Chaura incident",
  "Salt March", "Civil disobedience", "Simon Commission",
  "Poona Pact", "Round Table Conferences (India)", "Quit India Movement", "Mahatma Gandhi", "Jawaharlal Nehru",
  "Subhas Chandra Bose", "Indian National Army", "Bhagat Singh", "Chandra Shekhar Azad", "Bal Gangadhar Tilak",
  "Lala Lajpat Rai", "Gopal Krishna Gokhale", "Sardar Vallabhbhai Patel", "Maulana Abul Kalam Azad",
  "Sarojini Naidu", "Rajendra Prasad", "Jayaprakash Narayan", "Partition of India", "Independence Day (India)",
  "Satyagraha", "Vande Mataram", "Jana Gana Mana", "Salt March", "Swaraj"],
  kw=["gandhi", "congress", "satyagraha", "independence", "freedom struggle", "nationalism", "गांधी",
      "कांग्रेस", "सत्याग्रह", "स्वतंत्रता", "आंदोलन", "राष्ट्रवाद"])
t(SS, "history: modern world", "9-10", ["French Revolution", "Declaration of the Rights of Man and of the Citizen",
  "Napoleon", "Liberalism", "Socialism", "Russian Revolution", "Vladimir Lenin", "Bolsheviks", "Nazism",
  "Adolf Hitler", "Weimar Republic", "The Holocaust", "World War I", "World War II", "Industrial Revolution",
  "Nationalism", "Unification of Germany", "Unification of Italy", "Giuseppe Garibaldi", "Otto von Bismarck",
  "Romanticism", "Colonialism", "Imperialism", "Printing press", "Johannes Gutenberg", "Globalization",
  "Great Depression", "Bretton Woods system", "Indian indenture system",
  "Vietnam War", "Pastoralism", "Maasai people", "Forest Rights Act, 2006",
  "History of cricket", "Novel", "Urbanization"],
  kw=["revolution", "napoleon", "hitler", "nazi", "world war", "industrial", "क्रांति", "नाज़ी", "विश्व युद्ध",
      "औद्योगिक"])
t(SS, "bihar: history and culture", "6-10", ["Bihar", "History of Bihar", "Patna", "Gaya, India", "Bodh Gaya",
  "Nalanda", "Rajgir", "Vaishali (ancient city)", "Pataliputra", "Vikramashila", "Champaran", "Madhubani art",
  "Chhath", "Bhojpuri language", "Maithili language", "Magahi language", "Angika", "Sonepur Cattle Fair",
  "Kosi River", "Gandak River", "Son River", "Ganges", "Mahabodhi Temple", "Sher Shah Suri", "Bihar Sharif",
  "Valmiki National Park", "Vidyapati", "Ramdhari Singh Dinkar", "Bihar Legislative Assembly", "Sitamarhi",
  "Kesaria Stupa", "Barabar Caves", "Golghar", "Bihar Museum", "Kunwar Singh", "Darbhanga"],
  kw=["bihar", "patna", "nalanda", "बिहार", "पटना", "नालंदा", "मगध", "चंपारण"])
t(SS, "geography: earth and maps", "6", ["Earth", "Globe", "Latitude", "Longitude", "Equator", "Prime meridian",
  "Indian Standard Time", "Time zone", "Map", "Cartography", "Contour line", "Scale (map)", "Cardinal direction",
  "Compass rose", "Earth's rotation", "Earth's orbit", "Season", "Solstice", "Equinox", "Tropic of Cancer",
  "Tropic of Capricorn", "Arctic Circle", "Antarctic Circle", "Day", "Leap year", "Geographic coordinate system",
  "North Pole", "South Pole", "Hemispheres of Earth", "International Date Line"],
  kw=["latitude", "longitude", "equator", "map", "globe", "अक्षांश", "देशांतर", "भूमध्य रेखा", "मानचित्र"])
t(SS, "geography: landforms and the earth", "6-7", ["Continent", "Ocean", "Mountain", "Plateau", "Plain", "Desert",
  "Volcano", "Tsunami", "Landform", "River", "Erosion", "River delta", "Glacier", "Rock (geology)",
  "Igneous rock", "Sedimentary rock", "Metamorphic rock", "Rock cycle", "Mineral", "Internal structure of Earth",
  "Crust (geology)", "Mantle (geology)", "Earth's outer core", "Plate tectonics", "Fold mountains", "Meander",
  "Oxbow lake", "Waterfall", "Sand dune", "Beach", "Sea arch", "Ocean current",
  "Tide", "Wind wave", "Asia", "Africa", "Europe", "North America", "South America",
  "Australia (continent)", "Antarctica", "Pacific Ocean", "Atlantic Ocean", "Indian Ocean", "Arctic Ocean",
  "Southern Ocean"], kw=["mountain", "plateau", "plain", "volcano", "rock", "continent", "ocean", "पर्वत", "पठार",
  "मैदान", "ज्वालामुखी", "चट्टान", "महाद्वीप", "महासागर"])
t(SS, "geography: atmosphere and natural vegetation", "7", ["Atmosphere of Earth", "Troposphere",
  "Stratosphere", "Mesosphere", "Thermosphere", "Exosphere", "Solar irradiance",
  "Precipitation", "Vegetation", "Tropical rainforest", "Tropical and subtropical moist broadleaf forests",
  "Savanna", "Grassland", "Prairie", "Steppe", "Taiga", "Tundra", "Mangrove", "Sundarbans",
  "Amazon rainforest", "Sahara", "Ladakh", "Inuit", "Bedouin", "San people",
  "Tropical and subtropical dry broadleaf forests",
  "Deserts and xeric shrublands", "Montane ecosystems", "Temperate coniferous forest"], kw=["vegetation", "forest", "grassland", "rainforest", "वनस्पति",
  "घास के मैदान", "वर्षावन"])
t(SS, "geography: india", "6-9", ["Geography of India", "Himalayas", "Indo-Gangetic Plain", "Thar Desert",
  "Deccan Plateau", "Western Ghats", "Eastern Ghats", "Andaman and Nicobar Islands", "Lakshadweep",
  "Climate of India", "Monsoon of South Asia", "Drainage basin", "Brahmaputra River", "Indus River", "Yamuna",
  "Godavari River", "Krishna River", "Narmada River", "Kaveri", "Mahanadi", "Chilika Lake", "Wular Lake",
  "Western Disturbance", "Loo (wind)", "Mango shower", "Nor'wester",
  "Forests of India", "Wildlife of India", "Demographics of India", "States and union territories of India", "Indian subcontinent",
  "Indo-Gangetic Plain", "South India",
  "Aravalli Range", "Vindhya Range", "Satpura Range", "Rann of Kutch"],
  kw=["himalaya", "monsoon", "india", "ganga", "plateau", "हिमालय", "मानसून", "भारत", "गंगा", "नदी"])
t(SS, "geography: resources and development", "8-10", ["Resource", "Natural resource", "Land use",
  "Soil in India", "Alluvium", "Black cotton soil", "Laterite", "Red soil",
  "Aridisol", "Water resources", "Bhakra Dam", "Hirakud Dam", "Narmada Bachao Andolan", "Agriculture in India", "Rice", "Wheat", "Millet",
  "Pulse (legume)", "Sugarcane", "Tea", "Coffee", "Cotton", "Jute", "Natural rubber",
  "Green Revolution in India", "Operation Flood", "Shifting cultivation",
  "Plantation", "Iron ore", "Mica", "Bauxite", "Manganese", "Coal mining in India", "Energy in India",
  "Mining", "Manufacturing", "Industry (economics)", "Iron and steel industry in India", "Cotton mill", "Information technology in India",
  "Transport in India", "Indian Railways", "National Highways Authority of India",
  "Golden Quadrilateral", "Inland waterways of India", "Port", "Pipeline transport",
  "Communication", "Disaster management", "Conservation (ethic)"],
  kw=["resource", "soil", "agriculture", "mineral", "industry", "transport", "संसाधन", "कृषि", "खनिज",
      "उद्योग", "परिवहन", "मृदा"])
t(SS, "civics: democracy and government", "6-9", ["Democracy", "Government", "Monarchy", "Dictatorship",
  "Universal suffrage", "Election", "Elections in India", "Election Commission of India", "Electronic voting machine",
  "Political party", "Opposition (politics)", "Coalition government", "Representative democracy",
  "Direct democracy", "Rule of law", "Equality before the law", "Human rights", "Universal Declaration of Human Rights",
  "National Human Rights Commission of India", "Accountability", "Citizenship", "Women's suffrage",
  "Apartheid", "Nelson Mandela"],
  kw=["democracy", "election", "vote", "government", "लोकतंत्र", "चुनाव", "मतदान", "सरकार"])
t(SS, "civics: constitution and institutions", "8-9", ["Constitution of India", "Preamble to the Constitution of India",
  "Fundamental rights in India", "Directive Principles", "Fundamental Duties", "Constituent Assembly of India", "Parliament of India", "Lok Sabha", "Rajya Sabha",
  "President of India", "Vice President of India", "Prime Minister of India", "Union Council of Ministers", "Governor (India)", "Chief Minister (India)", "State Legislative Assembly (India)", "Supreme Court of India", "High courts of India",
  "Judiciary of India", "Public interest litigation in India", "Separation of powers", "Secularism in India",
  "Right to Information Act, 2005", "Right of Children to Free and Compulsory Education Act, 2009",
  "Law enforcement in India", "First information report", "Bill (law)", "Republic Day (India)"],
  kw=["constitution", "parliament", "lok sabha", "court", "fundamental rights", "संविधान", "संसद", "लोकसभा",
      "न्यायालय", "मौलिक अधिकार"])
t(SS, "civics: local government and society", "6-8", ["Panchayati raj in India", "Gram panchayat", "Gram sabha",
  "Panchayat samiti", "Zila parishad", "Municipal corporation", "Municipal governance in India", "District collector", "Patwari", "Tehsildar", "Cultural diversity", "Discrimination", "Prejudice", "Stereotype", "Untouchability", "Gender equality",
  "Women in India", "Dalit", "Social exclusion",
  "Minority group", "Self-help group (finance)", "Water supply and sanitation in India", "Public health",
  "Media of India", "Advertising", "Haat bazaar", "Unorganised sector"],
  kw=["panchayat", "municipal", "discrimination", "equality", "पंचायत", "नगर निगम", "भेदभाव", "समानता"])
t(SS, "civics: federalism, power sharing, parties", "10", ["Federalism", "Federalism in India", "Consociationalism", "Belgium", "Sri Lanka", "Sri Lankan Civil War", "Decentralization",
  "73rd Amendment of the Constitution of India",
  "States Reorganisation Act, 1956", "Languages of India",
  "Eighth Schedule to the Constitution of India", "Pressure group", "Social movement", "Communalism",
  "Caste politics", "Bharatiya Janata Party", "List of political parties in India",
  "Anti-defection law"], kw=["federal", "power sharing", "decentral", "party", "संघवाद", "सत्ता की साझेदारी",
  "राजनीतिक दल"])
t(SS, "economics", "9-10", ["Economy", "Economy of India", "Gross domestic product", "Per capita income",
  "Human Development Index", "Poverty in India", "Poverty threshold", "Unemployment", "Disguised unemployment",
  "Three-sector model", "Primary sector of the economy", "Secondary sector of the economy",
  "Tertiary sector of the economy", "Informal economy", "Money", "Barter",
  "Bank", "Reserve Bank of India", "Credit (finance)", "Collateral (finance)", "Self-help group (finance)",
  "Microfinance", "Grameen Bank", "Muhammad Yunus", "Multinational corporation", "World Trade Organization",
  "Economic liberalisation in India", "Foreign direct investment", "Special economic zone", "Consumer protection",
  "Consumer Protection Act, 2019", "ISI mark", "Agmark", "BIS hallmark", "Market (economics)",
  "Mahatma Gandhi National Rural Employment Guarantee Act, 2005", "Public distribution system",
  "Food security", "Buffer stock", "Minimum support price (India)", "Food Corporation of India",
  "National Food Security Act, 2013", "Sustainable development", "Tax", "Goods and Services Tax (India)",
  "Inflation", "Literacy in India", "Infant mortality", "Village", "Factors of production",
  "Capital (economics)", "Labour economics", "Entrepreneurship"],
  kw=["economy", "gdp", "income", "poverty", "bank", "credit", "money", "consumer", "अर्थव्यवस्था", "आय",
      "गरीबी", "निर्धनता", "बैंक", "साख", "मुद्रा", "उपभोक्ता"])

# ------------------------------------------------------------------ English (grammar, writing, literature)
E = "english"
t(E, "grammar: parts of speech", "6-10", ["Part of speech", "Noun", "Proper noun", "Pronoun", "Verb", "Adjective",
  "Adverb", "Preposition and postposition", "Conjunction (grammar)", "Interjection", "Article (grammar)",
  "English articles", "Determiner", "Modal verb", "Auxiliary verb", "Gerund", "Participle", "Infinitive",
  "Count noun", "Mass noun", "Collective noun", "Possessive"],
  kw=["noun", "pronoun", "verb", "adjective", "adverb", "preposition", "conjunction", "article"])
t(E, "grammar: tense, voice, speech", "6-10", ["Grammatical tense", "English verbs", "Simple present",
  "Present continuous", "Present perfect", "Simple past", "Past continuous", "Past perfect", "Future tense",
  "Uses of English verb forms", "Active voice", "Passive voice", "English passive voice", "Indirect speech",
  "Direct speech", "Agreement (linguistics)", "Conditional sentence",
  "Question", "Imperative mood", "Negation"], kw=["tense", "passive", "active voice", "reported speech",
  "indirect speech"])
t(E, "grammar: sentences and punctuation", "6-10", ["Sentence (linguistics)", "Subject (grammar)",
  "Predicate (grammar)", "Object (grammar)", "Clause", "Relative clause", "Dependent clause", "Phrase",
  "English grammar", "Word order", "Punctuation", "Comma", "Apostrophe", "Question mark", "Exclamation mark",
  "Full stop", "Quotation mark", "Capitalization", "Colon (punctuation)", "Semicolon", "Hyphen"],
  kw=["sentence", "clause", "phrase", "punctuation", "comma", "subject", "predicate"])
t(E, "vocabulary and figures of speech", "6-10", ["Synonym", "Antonym", "Homonym", "Homophone", "Prefix",
  "Suffix", "Compound (linguistics)", "Idiom", "Proverb", "Phrasal verb", "Figure of speech", "Simile",
  "Metaphor", "Personification", "Alliteration", "Onomatopoeia", "Hyperbole", "Irony", "Rhyme", "Rhyme scheme",
  "Anaphora (rhetoric)", "Imagery", "Oxymoron", "Pun",
  "Spelling", "Dictionary", "Etymology"], kw=["synonym", "antonym", "idiom", "simile", "metaphor", "rhyme",
  "prefix", "suffix"])
t(E, "writing and literature forms", "6-10", ["Poetry", "Short story", "Essay", "Letter (message)",
  "Autobiography", "Biography", "Diary", "Fable", "Folklore", "Fairy tale", "Novel", "Drama", "Play (theatre)",
  "Narrative", "Character (arts)", "Plot (narrative)", "Theme (narrative)", "Setting (narrative)", "Sonnet",
  "Ballad", "Limerick (poetry)", "Haiku", "Free verse", "Report", "Advertising", "Abstract (summary)", "Paragraph", "Debate", "Public speaking", "Narrative", "Panchatantra", "Jataka tales", "Aesop's Fables",
  "Hitopadesha", "Birbal", "Tenali Rama"],
  kw=["poem", "story", "essay", "letter", "fable", "diary", "poet", "author"])
t(E, "authors and poets", "6-10", ["Rabindranath Tagore", "Ruskin Bond", "R. K. Narayan", "Sarojini Naidu",
  "William Wordsworth", "Robert Frost", "William Shakespeare", "Rudyard Kipling", "Lewis Carroll",
  "Oscar Wilde", "Leo Tolstoy", "O. Henry", "Anton Chekhov", "Mulk Raj Anand", "Premchand", "Toru Dutt",
  "Jim Corbett", "Helen Keller", "Anne Frank", "Robert Louis Stevenson", "Mark Twain", "Charles Dickens",
  "Emily Dickinson", "John Keats", "Walt Whitman", "Hans Christian Andersen", "Brothers Grimm",
  "Gitanjali", "Kabuliwala (story)", "Malgudi Days"],
  kw=["tagore", "wordsworth", "shakespeare", "frost", "ruskin bond", "narayan"])

# ------------------------------------------------------------------ Hindi (grammar and literature; Hindi titles)
H = "hindi"
t(H, "व्याकरण: शब्द और पद", "6-10", hi=["हिन्दी व्याकरण", "संज्ञा", "सर्वनाम", "विशेषण", "क्रिया",
  "क्रियाविशेषण", "सम्बन्धबोधक", "समुच्चयबोधक", "विस्मयादिबोधक", "निपात", "कारक", "वचन (व्याकरण)", "लिंग (व्याकरण)",
  "काल (व्याकरण)", "वाच्य", "पद (व्याकरण)", "शब्द", "तत्सम", "तद्भव", "देशज", "शब्द-भेद"],
  kw=["संज्ञा", "सर्वनाम", "विशेषण", "क्रिया", "कारक", "वचन", "लिंग", "काल", "वाच्य"])
t(H, "व्याकरण: संधि, समास, उपसर्ग, प्रत्यय", "7-10", hi=["संधि", "समास", "उपसर्ग", "प्रत्यय", "स्वर संधि",
  "व्यंजन संधि", "विसर्ग संधि", "तत्पुरुष समास", "द्वंद्व समास", "बहुव्रीहि समास", "अव्ययीभाव समास", "कर्मधारय समास",
  "द्विगु समास"], kw=["संधि", "समास", "उपसर्ग", "प्रत्यय"])
t(H, "व्याकरण: वाक्य, वर्ण, विराम", "6-10", hi=["वाक्य", "वर्ण", "वर्णमाला", "स्वर", "व्यंजन", "देवनागरी",
  "मात्रा", "अनुस्वार", "चन्द्रबिन्दु", "विराम चिह्न", "हिन्दी वर्तनी", "उच्चारण", "मुहावरा", "लोकोक्ति",
  "पर्यायवाची", "विलोम शब्द", "अनेकार्थी शब्द", "श्रुतिसमभिन्नार्थक शब्द"],
  kw=["वाक्य", "वर्ण", "स्वर", "व्यंजन", "मुहावरा", "लोकोक्ति", "पर्यायवाची", "विलोम"])
t(H, "काव्यशास्त्र: रस, छंद, अलंकार", "9-10", hi=["रस (काव्य शास्त्र)", "अलंकार", "छन्द", "दोहा", "चौपाई",
  "सोरठा", "रोला", "कवित्त", "सवैया", "अनुप्रास अलंकार", "यमक अलंकार", "श्लेष अलंकार", "उपमा अलंकार",
  "रूपक अलंकार", "उत्प्रेक्षा अलंकार", "अतिशयोक्ति अलंकार", "मानवीकरण", "शृंगार रस", "करुण रस", "वीर रस",
  "हास्य रस", "शान्त रस"], kw=["रस", "छंद", "छन्द", "अलंकार", "दोहा", "चौपाई"])
t(H, "हिन्दी साहित्य: इतिहास और विधाएँ", "6-10", hi=["हिन्दी साहित्य", "हिन्दी साहित्य का इतिहास", "आदिकाल",
  "भक्तिकाल", "रीतिकाल", "आधुनिक काल", "छायावाद", "प्रगतिवाद", "प्रयोगवाद", "नई कविता", "कहानी", "उपन्यास",
  "निबन्ध", "नाटक", "एकांकी", "संस्मरण", "रेखाचित्र", "आत्मकथा", "जीवनी", "यात्रा वृत्तांत", "रिपोर्ताज",
  "पत्र-लेखन", "डायरी", "कविता", "लोककथा", "पंचतंत्र", "हिन्दी", "हिंदी दिवस", "खड़ी बोली", "अवधी",
  "ब्रजभाषा", "भोजपुरी भाषा", "मैथिली भाषा", "मगही भाषा"],
  kw=["साहित्य", "कहानी", "उपन्यास", "निबंध", "कविता", "नाटक", "भक्तिकाल", "छायावाद"])
t(H, "हिन्दी साहित्यकार", "6-10", hi=["कबीर", "तुलसीदास", "सूरदास", "मीराबाई", "रहीम", "रसखान", "बिहारी",
  "मलिक मोहम्मद जायसी", "भारतेन्दु हरिश्चन्द्र", "प्रेमचंद", "जयशंकर प्रसाद", "सूर्यकान्त त्रिपाठी 'निराला'",
  "महादेवी वर्मा", "सुमित्रानन्दन पन्त", "मैथिलीशरण गुप्त", "रामधारी सिंह 'दिनकर'", "हरिवंश राय बच्चन",
  "फणीश्वरनाथ रेणु", "नागार्जुन", "रामवृक्ष बेनीपुरी", "सुभद्रा कुमारी चौहान", "माखनलाल चतुर्वेदी",
  "हजारी प्रसाद द्विवेदी", "महावीर प्रसाद द्विवेदी", "रामचन्द्र शुक्ल", "यशपाल", "भीष्म साहनी", "अमृतलाल नागर",
  "सर्वेश्वरदयाल सक्सेना", "केदारनाथ अग्रवाल", "रघुवीर सहाय", "विद्यापति", "गोपाल सिंह नेपाली",
  "मन्नू भंडारी", "हरिशंकर परसाई", "शिवपूजन सहाय", "राहुल सांकृत्यायन", "सच्चिदानंद हीरानंद वात्स्यायन 'अज्ञेय'",
  "मुक्तिबोध", "रामनरेश त्रिपाठी"],
  kw=["कबीर", "तुलसी", "सूरदास", "प्रेमचंद", "निराला", "दिनकर", "महादेवी", "पंत"])

TOPICS = T
SUBJECTS = ("maths", "science", "social_science", "english", "hindi")


def en_titles():
    """(title, topic dict) for every English title, first topic wins."""
    seen, out = set(), []
    for tp in T:
        for x in tp["en"]:
            if x not in seen:
                seen.add(x)
                out.append((x, tp))
    return out


def hi_titles():
    seen, out = set(), []
    for tp in T:
        for x in tp["hi"]:
            if x not in seen:
                seen.add(x)
                out.append((x, tp))
    return out


# ------------------------------------------------------------------ keyword tagger
def _kw_list():
    out = []
    for tp in T:
        words = set(k.lower() for k in tp["kw"])
        for x in tp["en"]:
            w = re.sub(r"\s*\(.*?\)", "", x).lower()
            if len(w) >= 4:
                words.add(w)
        for x in tp["hi"]:
            w = re.sub(r"\s*\(.*?\)", "", x)
            if len(w) >= 2:
                words.add(w)
        out.append((tp, sorted(words)))
    return out


_KW = None


def guess_topic(text: str, subject_hint: str | None = None):
    """Best (subject, topic, class hint) by keyword hits; subject_hint narrows the search. None if no hit."""
    global _KW
    if _KW is None:
        _KW = [(tp, [(re.compile(r"(?<![\wऀ-ॿ])" + re.escape(w), re.I), 1 + w.count(" ")) for w in ws])
               for tp, ws in _kw_list()]
    low = text[:6000]
    best, score = None, 0
    for tp, pats in _KW:
        if subject_hint and tp["subject"] != subject_hint:
            continue
        s = sum(min(3, len(p.findall(low))) * wt for p, wt in pats)  # longer phrases count more
        if s > score:
            best, score = tp, s
    if best is None or score < 2:
        return None
    return best["subject"], best["topic"], best["cls"]
