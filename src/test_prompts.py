S = " Reply with only the answer, no explanation."

PROMPTS = [
    # knowledge
    {"id": "k01", "cat": "knowledge", "q": "What is the capital of Australia?" + S, "pat": r"canberra"},
    {"id": "k02", "cat": "knowledge", "q": "What is the chemical symbol for gold?" + S, "pat": r"\bAu\b", "cs": True},
    {"id": "k03", "cat": "knowledge", "q": "Who wrote Pride and Prejudice?" + S, "pat": r"austen"},
    {"id": "k04", "cat": "knowledge", "q": "How many continents are there?" + S, "pat": r"\b(seven|7)\b"},
    {"id": "k05", "cat": "knowledge", "q": "What is the largest planet in the solar system?" + S, "pat": r"jupiter"},
    {"id": "k06", "cat": "knowledge", "q": "In which year did World War II end?" + S, "pat": r"1945"},
    {"id": "k07", "cat": "knowledge", "q": "What is the approximate speed of light in km/s?" + S, "pat": r"299,?79\d|300,?000"},
    {"id": "k08", "cat": "knowledge", "q": "What is the powerhouse of the cell?" + S, "pat": r"mitochondri"},
    {"id": "k09", "cat": "knowledge", "q": "What does HTML stand for?" + S, "pat": r"hyper\s?text markup language"},
    {"id": "k10", "cat": "knowledge", "q": "What is the time complexity of binary search in Big-O notation?" + S, "pat": r"log"},
    # reasoning / math
    {"id": "r01", "cat": "reasoning", "q": "What is 17 × 24?" + S, "pat": r"\b408\b"},
    {"id": "r02", "cat": "reasoning", "q": "A train travels at 60 km/h for 2.5 hours. How far does it go in km?" + S, "pat": r"\b150\b"},
    {"id": "r03", "cat": "reasoning", "q": "If 3 pencils cost $1.50, how much do 12 pencils cost?" + S, "pat": r"\b6(\.00)?\b"},
    {"id": "r04", "cat": "reasoning", "q": "What is the sum of the integers from 1 to 10?" + S, "pat": r"\b55\b"},
    {"id": "r05", "cat": "reasoning", "q": "What comes next in the sequence 2, 6, 18, 54?" + S, "pat": r"\b162\b"},
    {"id": "r06", "cat": "reasoning", "q": "Alice is older than Bob. Bob is older than Carol. Who is the youngest?" + S, "pat": r"carol"},
    {"id": "r07", "cat": "reasoning", "q": "What is 15% of 240?" + S, "pat": r"\b36\b"},
    {"id": "r08", "cat": "reasoning", "q": "What is the square root of 144?" + S, "pat": r"\b12\b"},
    {"id": "r09", "cat": "reasoning", "q": "A farmer has 17 sheep. All but 9 die. How many are left?" + S, "pat": r"\b9\b"},
    {"id": "r10", "cat": "reasoning", "q": "What is the next prime number after 13?" + S, "pat": r"\b17\b"},
    # extraction
    {"id": "e01", "cat": "extraction", "q": "Extract the email address from this text: 'Contact Priya at priya.sharma@example.com by Friday.'" + S, "pat": r"priya\.sharma@example\.com"},
    {"id": "e02", "cat": "extraction", "q": "Extract the date from this text: 'The meeting was moved to 14 March 2025 at 3pm.'" + S, "pat": r"14 March 2025|March 14,? 2025"},
    {"id": "e03", "cat": "extraction", "q": "An invoice says: 'Total due: ₹4,500 by June 3.' What is the total amount due?" + S, "pat": r"4,?500"},
    {"id": "e04", "cat": "extraction", "q": "Rohan moved from Pune to Bengaluru last year. Which city does he live in now?" + S, "pat": r"bengaluru"},
    {"id": "e05", "cat": "extraction", "q": "Which is the cheapest: Laptop $900, Phone $500, Tablet $300?" + S, "pat": r"tablet"},
    # instruction following
    {"id": "i01", "cat": "instruction", "q": "Reply with exactly one word: YES", "pat": r"^\W*YES\W*$"},
    {"id": "i02", "cat": "instruction", "q": "Name three fruits as a comma-separated list on one line. Output nothing else.", "pat": r"^\s*[A-Za-z]+\s*,\s*[A-Za-z]+\s*,\s*[A-Za-z]+\s*\.?\s*$"},
    {"id": "i03", "cat": "instruction", "q": "Write the word banana in all capital letters. Output nothing else.", "pat": r"^\W*BANANA\W*$", "cs": True},
    {"id": "i04", "cat": "instruction", "q": "Output a valid JSON object with a single key 'ok' set to true. Output JSON only.", "pat": r"\{\s*\"ok\"\s*:\s*true\s*\}"},
    {"id": "i05", "cat": "instruction", "q": "Translate 'Good morning' to Spanish." + S, "pat": r"buenos d[ií]as"},
]

FILLER = "The quarterly report discusses routine operational matters and logistics. " * 100
def make_long_prompt(n):
    return (f"Document #{n}.\n" + FILLER + "The secret code is PINEAPPLE-42. "
            + FILLER + "\nWhat is the secret code? Reply with only the code.")