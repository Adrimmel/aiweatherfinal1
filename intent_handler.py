import re
import random
import datetime
import urllib.request
import urllib.error
import urllib.parse
import json
import html

# ---------------------------------------------------------------------------
# Попытка импорта joblib / spaCy (если модель обучена)
# ---------------------------------------------------------------------------

_USE_ML      = False
_USE_BERT    = False
_model       = None
_nlp         = None
_tfidf       = None

try:
    import joblib
    import numpy as np
    from scipy.sparse import hstack, csr_matrix
    import spacy

    # Загружаем spaCy
    try:
        _nlp = spacy.load("ru_core_news_md")
    except OSError:
        _nlp = spacy.load("ru_core_news_sm")

    _model = joblib.load("model.pkl")

    # Пробуем загрузить vectorizer.pkl (гибридная модель TF-IDF + Embeddings)
    try:
        _tfidf   = joblib.load("vectorizer.pkl")
        _USE_ML  = True
        print("✅ ML-модель загружена (TF-IDF + Word Embeddings + LinearSVC)")
    except FileNotFoundError:
        # Старая модель — только embeddings
        _USE_ML  = True
        print("✅ ML-модель загружена (Word Embeddings + LogisticRegression)")

except Exception as e:
    _USE_ML = False
    print(f"⚠️  ML-модель не загружена ({e}). Используется keyword-классификатор.")

# Попытка загрузить BERT (intent_model/)
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    _bert_tokenizer = AutoTokenizer.from_pretrained("./intent_model")
    _bert_model     = AutoModelForSequenceClassification.from_pretrained("./intent_model")
    _bert_model.eval()
    _USE_BERT = True
    print("✅ BERT-модель загружена (intent_model/) — используется приоритетно")
except Exception:
    _USE_BERT = False

# ---------------------------------------------------------------------------
# Попытка импорта speech_recognition / pyttsx3 (опционально)
# ---------------------------------------------------------------------------

try:
    import speech_recognition as sr
    import pyttsx3
    _VOICE_AVAILABLE = True
except ImportError:
    _VOICE_AVAILABLE = False


# ===========================================================================
# 1. KEYWORD-BASED FALLBACK CLASSIFIER
# ===========================================================================

_PATTERNS = {
    "weather_yesterday": [
        r"\bвчера\b",
        r"вчерашн",
        r"за вчера",
        r"прошлый день",
        r"прошлой ночью",
        r"прошлым вечером",
        r"прошлым утром",
    ],
    "weather_tomorrow": [
        r"\bзавтра\b",
        r"на завтра",
        r"послезавтра",
        r"завтрашн",
        r"следующий день",
    ],
    "weather_future": [
        r"на \d+ дн",
        r"на неделю",
        r"следующ\w+ недел",
        r"на выходны",
        r"в выходные",
        r"на суббот",
        r"на воскресень",
        r"на пятниц",
        r"с понедельника",
        r"прогноз на",
        r"на ближайш",
        r"на несколько дн",
        r"до конца недели",
        r"ближайшие дни",
        r"грядущ\w+ выходн",
    ],
    "weather": [
        r"погод",
        r"температур",
        r"дождь",
        r"снег",
        r"ветер",
        r"облачн",
        r"гроз",
        r"тепл",
        r"холодн",
        r"мороз",
        r"солнечн",
        r"влажност",
        r"давление",
        r"осадк",
        r"зонт",
        r"куртк",
        r"заморозок",
        r"сегодня",
    ],
    "joke": [
        r"анекдот",
        r"шутк",
        r"пошути",
        r"рассмеши",
        r"смешн",
        r"весёл",
        r"funny",
        r"joke",
        r"улыбн",
        r"посмеяться",
        r"настроение подними",
        r"хочу посмеяться",
        r"хочу услышать",
        r"давай шутку",
        r"юмор",
    ],
    "greeting": [
        r"\bпривет\b",
        r"\bздравствуй",
        r"\bдоброе утро\b",
        r"\bдобрый (день|вечер)\b",
        r"\bхай\b",
        r"\bсалют\b",
        r"\bhello\b",
        r"\bhi\b",
        r"\bхелло\b",
        r"\bку\b",
        r"\bалло\b",
        r"\byo\b",
        r"здорово",
    ],
    "goodbye": [
        r"\bпока\b",
        r"до свидания",
        r"до встречи",
        r"до завтра",
        r"\bвыход\b",
        r"\bвыйти\b",
        r"\bquit\b",
        r"\bexit\b",
        r"\bbye\b",
        r"прощай",
        r"всего доброго",
        r"спокойной ночи",
        r"ухожу",
        r"завершить работу",
    ],
    "time": [
        r"сколько времени",
        r"который час",
        r"скажи время",
        r"текущее время",
        r"what time",
        r"сейчас сколько",
        r"время покажи",
    ],
    "date": [
        r"какое число",
        r"какая дата",
        r"какой день",
        r"сегодняшняя дата",
        r"текущая дата",
        r"что за день",
        r"какой месяц",
        r"какой год",
        r"какой день недели",
    ],
    "stats": [
        r"статистик",
        r"топ город",
        r"рейтинг",
        r"популярн",
        r"аналитик",
        r"чаще всего",
        r"сколько раз",
    ],
    "history": [
        r"истори",
        r"последние запросы",
        r"что спрашивал",
        r"мои запросы",
        r"лог запросов",
        r"прошлые запросы",
        r"список.*вопрос",
        r"что.*искал",
    ],
    "help": [
        r"что ты умеешь",
        r"что умеешь",
        r"помощь",
        r"справка",
        r"помоги",
        r"инструкция",
        r"команды",
        r"как пользоваться",
        r"\bhelp\b",
        r"возможности",
        r"с чего начать",
        r"что можно спросить",
    ],
    "smalltalk": [
        r"как дела",
        r"как ты",
        r"как жизнь",
        r"что нового",
        r"как настроение",
        r"ты живой",
        r"ты робот",
        r"расскажи о себе",
        r"ты умный",
        r"поговори",
        r"скучно",
        r"ты настоящий",
        r"что ты такое",
    ],
}

# Порядок: специфичные → общие
_INTENT_ORDER = [
    "weather_yesterday",
    "weather_tomorrow",
    "weather_future",
    "weather",
    "joke",
    "greeting",
    "goodbye",
    "time",
    "date",
    "stats",
    "history",
    "help",
    "smalltalk",
]


def _classify_keyword(text: str) -> str:
    """Keyword-based классификатор (fallback)."""
    t = text.lower()
    for intent in _INTENT_ORDER:
        for pattern in _PATTERNS.get(intent, []):
            if re.search(pattern, t):
                return intent
    return "unknown"


def _classify_ml(text: str) -> tuple[str, float]:
    """ML-классификатор: TF-IDF + Embeddings (или только Embeddings)."""
    if _tfidf is not None:
        # Гибридная модель (train_model.py новой версии)
        tfidf_vec = _tfidf.transform([text])
        emb_vec   = csr_matrix(_nlp(text.lower()).vector.reshape(1, -1))
        vec = hstack([tfidf_vec, emb_vec])
    else:
        # Старая модель — только embeddings
        vec = _nlp(text.lower()).vector.reshape(1, -1)
    proba  = _model.predict_proba(vec)
    conf   = float(max(proba[0]))
    intent = _model.predict(vec)[0]
    return intent, conf


def _classify_bert(text: str) -> tuple[str, float]:
    """BERT-классификатор (самый точный, если обучен)."""
    inputs = _bert_tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = _bert_model(**inputs)
    probs     = torch.softmax(outputs.logits, dim=1)[0]
    pred_idx  = torch.argmax(outputs.logits, dim=1).item()
    conf      = probs[pred_idx].item()
    intent    = _bert_model.config.id2label[pred_idx]
    return intent, conf


def classify_intent(text: str) -> str:
    """
    Основной классификатор (приоритет от высшего к низшему):
    1. Regex для временных погодных интентов и шуток.
    2. BERT — если обучен (intent_model/).
    3. Гибридный ML (TF-IDF + Embeddings) — если есть model.pkl + vectorizer.pkl.
    4. Keyword fallback.
    """
    t = text.lower()

    # Временные погодные интенты — regex всегда точнее
    for time_intent in ("weather_yesterday", "weather_tomorrow", "weather_future"):
        for pattern in _PATTERNS[time_intent]:
            if re.search(pattern, t):
                return time_intent

    # Шутки — тоже regex (не смешивать со smalltalk)
    for pattern in _PATTERNS["joke"]:
        if re.search(pattern, t):
            return "joke"

    # BERT (если обучен)
    if _USE_BERT:
        intent, conf = _classify_bert(text)
        if conf >= 0.6:
            return intent

    # Гибридный ML
    if _USE_ML:
        intent, conf = _classify_ml(text)
        if conf >= 0.45:
            return intent

    return _classify_keyword(text)


# ===========================================================================
# 2. ПАРСЕР ГОРОДА
# ===========================================================================

_CITY_PREPS = r"(?:в|во|из|для|про|по)\s+"

# Нормализация городов: падежная форма → каноническое название
_CITY_NORMALIZATION = {
    "москве": "Москва", "москву": "Москва", "москвы": "Москва", "москва": "Москва",
    "питере": "Санкт-Петербург", "питера": "Санкт-Петербург", "питер": "Санкт-Петербург",
    "петербурге": "Санкт-Петербург", "петербурга": "Санкт-Петербург",
    "санкт-петербурге": "Санкт-Петербург", "санкт-петербурга": "Санкт-Петербург",
    "казани": "Казань", "казань": "Казань",
    "новосибирске": "Новосибирск", "новосибирска": "Новосибирск", "новосибирск": "Новосибирск",
    "екатеринбурге": "Екатеринбург", "екатеринбурга": "Екатеринбург", "екатеринбург": "Екатеринбург",
    "нижнем": "Нижний Новгород", "нижнем новгороде": "Нижний Новгород",
    "нижнего": "Нижний Новгород", "нижний": "Нижний Новгород",
    "самаре": "Самара", "самары": "Самара", "самара": "Самара",
    "ростове": "Ростов-на-Дону", "ростова": "Ростов-на-Дону", "ростов": "Ростов-на-Дону",
    "сочи": "Сочи",
    "краснодаре": "Краснодар", "краснодара": "Краснодар", "краснодар": "Краснодар",
    "омске": "Омск", "омска": "Омск", "омск": "Омск",
    "воронеже": "Воронеж", "воронежа": "Воронеж", "воронеж": "Воронеж",
    "перми": "Пермь", "пермь": "Пермь",
    "уфе": "Уфа", "уфа": "Уфа",
    "волгограде": "Волгоград", "волгограда": "Волгоград", "волгоград": "Волгоград",
    "красноярске": "Красноярск", "красноярска": "Красноярск", "красноярск": "Красноярск",
    "челябинске": "Челябинск", "челябинска": "Челябинск", "челябинск": "Челябинск",
    "тюмени": "Тюмень", "тюмень": "Тюмень",
    "владивостоке": "Владивосток", "владивостока": "Владивосток", "владивосток": "Владивосток",
    "хабаровске": "Хабаровск", "хабаровска": "Хабаровск", "хабаровск": "Хабаровск",
    "иркутске": "Иркутск", "иркутска": "Иркутск", "иркутск": "Иркутск",
    "ярославле": "Ярославль", "ярославля": "Ярославль", "ярославль": "Ярославль",
    "барнауле": "Барнаул", "барнаула": "Барнаул", "барнаул": "Барнаул",
    "тольятти": "Тольятти",
    "ижевске": "Ижевск", "ижевска": "Ижевск", "ижевск": "Ижевск",
    "улан-удэ": "Улан-Удэ",
    "махачкале": "Махачкала", "махачкалы": "Махачкала", "махачкала": "Махачкала",
    "хабаровск": "Хабаровск",
    "новгороде": "Нижний Новгород",
}


def extract_city(text: str) -> str | None:
    """
    Извлекает название города из текста.
    Работает с любым регистром и падежными формами.
    """
    t = text.lower().strip()

    # 1. Двусловные города: «в нижнем новгороде», «в санкт-петербурге»
    two_word = re.search(
        r"(?:в|во|из|для|про|по)\s+([а-яё]+(?:-[а-яё]+)?)\s+([а-яё]+)",
        t,
    )
    if two_word:
        candidate2 = two_word.group(1) + " " + two_word.group(2)
        if candidate2 in _CITY_NORMALIZATION:
            return _CITY_NORMALIZATION[candidate2]
        if two_word.group(1) in _CITY_NORMALIZATION:
            return _CITY_NORMALIZATION[two_word.group(1)]

    # 2. Однословный город после предлога (строчные буквы)
    one_word = re.search(
        r"(?:в|во|из|для|про|по)\s+([а-яё][а-яё]+(?:-[а-яё]+)?)",
        t,
    )
    if one_word:
        candidate = one_word.group(1)
        if candidate in _CITY_NORMALIZATION:
            return _CITY_NORMALIZATION[candidate]
        return candidate.capitalize()

    # 3. Слово с заглавной буквы в оригинальном тексте (запасной метод)
    match = re.search(
        _CITY_PREPS + r"([А-ЯЁ][а-яё]+(?:-[А-ЯЁа-яё]+)?)",
        text,
    )
    return match.group(1) if match else None


# ===========================================================================
# 3. АНЕКДОТЫ С anekdot.ru
# ===========================================================================

_JOKE_CACHE: list[str] = []

_FALLBACK_JOKES = [
    "Программист зашёл в лифт. Нажал кнопку этажа. Ждёт. Двери не закрываются. Выходит, нажимает снаружи — ничего. Звонит другу: «Лифт не работает». Друг: «А ты закрыть нажал?»",
    "— Сынок, как дела в школе?\n— Нормально, папа.\n— Что по математике?\n— Хорошо.\n— А по физике?\n— Тоже.\n— А что ел сегодня?\n— Не помню.\n— Ясно, программистом будешь.",
    "Метеоролог — единственная профессия, где можно ошибаться каждый день и всё равно не уволят.",
    "— Какой прогноз погоды на завтра?\n— Тридцать процентов вероятности дождя.\n— А на послезавтра?\n— Семьдесят процентов, что вчера ошиблись.",
    "Диетолог сказал: «Ешьте то, что приготовила природа.» С тех пор каждый день ем облака.",
    "— Как вы узнаёте о погоде?\n— Смотрю в окно.\n— А если за окном сосед?\n— Смотрю на него — по одежде.",
    "Синоптики предсказали снег. Дворники вышли. Снега нет. Дворники вернулись. Начался снег.",
    "— Почему у тебя всегда дождевик с собой?\n— Работаю синоптиком. Я-то знаю, что они предсказывают.",
    "Объявление: «Продаётся зонт. Почти новый. Был в использовании один раз — не помогло.»",
    "Спрашивают у синоптика: «Каким будет лето?» — «Не знаю». — «А осень?» — «Не знаю». — «Хоть что-нибудь знаешь?» — «Зима после осени.»",
    "— Откуда вы знаете, что завтра будет дождь?\n— Просто дал такой прогноз — на всякий случай.",
    "Погода в России: 9 месяцев зима, остальное — лето не наступило.",
]


def _fetch_joke_from_web() -> str | None:
    """Парсит случайный анекдот с anekdot.ru."""
    try:
        req = urllib.request.Request(
            "https://www.anekdot.ru/random/anekdot/",
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept-Language": "ru-RU,ru;q=0.9",
                "Accept": "text/html,application/xhtml+xml",
            },
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = resp.read().decode("utf-8", errors="ignore")

        matches = re.findall(
            r'<div\s+class="text"[^>]*>(.*?)</div>',
            body,
            re.DOTALL,
        )
        if matches:
            joke = random.choice(matches)
            joke = re.sub(r"<[^>]+>", "", joke)
            joke = html.unescape(joke).strip()
            joke = re.sub(r"\n{3,}", "\n\n", joke)
            if len(joke) > 30:
                return joke

    except Exception:
        pass
    return None


def get_joke() -> str:
    """Возвращает анекдот: сначала пробует веб, потом fallback-список."""
    joke = _fetch_joke_from_web()
    if joke:
        return "😄 " + joke

    if not _JOKE_CACHE:
        _JOKE_CACHE.extend(_FALLBACK_JOKES)
        random.shuffle(_JOKE_CACHE)
    return "😄 " + _JOKE_CACHE.pop()


# ===========================================================================
# 3.5 РЕАЛЬНАЯ ПОГОДА — Open-Meteo (бесплатно, без ключа)
# ===========================================================================

_WMO_CODES = {
    0: "ясно ☀️", 1: "преимущественно ясно 🌤", 2: "переменная облачность ⛅",
    3: "пасмурно ☁️", 45: "туман 🌫", 48: "изморозь 🌫",
    51: "лёгкая морось 🌦", 53: "морось 🌦", 55: "сильная морось 🌧",
    61: "небольшой дождь 🌦", 63: "дождь 🌧", 65: "сильный дождь 🌧",
    71: "небольшой снег 🌨", 73: "снег 🌨", 75: "сильный снег ❄️",
    77: "снежная крупа 🌨", 80: "ливень 🌧", 81: "сильный ливень 🌧",
    82: "очень сильный ливень ⛈", 85: "снегопад 🌨", 86: "сильный снегопад ❄️",
    95: "гроза ⛈", 96: "гроза с градом ⛈", 99: "сильная гроза с градом ⛈",
}

_WIND_DIR = ["С", "СВ", "В", "ЮВ", "Ю", "ЮЗ", "З", "СЗ"]


def _geocode_city(city: str) -> tuple[float, float] | None:
    """Получает координаты города через Open-Meteo Geocoding API."""
    try:
        q = urllib.parse.quote(city)
        url = f"https://geocoding-api.open-meteo.com/v1/search?name={q}&count=1&language=ru&format=json"
        req = urllib.request.Request(url, headers={"User-Agent": "WeatherBot/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode())
        results = data.get("results")
        if results:
            return results[0]["latitude"], results[0]["longitude"]
    except Exception:
        pass
    return None


def _fetch_weather(city: str, date_offset: int = 0) -> str:
    """
    Получает реальную погоду для города.
    date_offset: 0=сегодня, -1=вчера, 1=завтра, N=N дней вперёд.
    """
    coords = _geocode_city(city)
    if not coords:
        return f"❌ Не удалось найти город «{city}». Проверьте название."

    lat, lon = coords
    today = datetime.date.today()
    target = today + datetime.timedelta(days=date_offset)
    date_str = target.strftime("%Y-%m-%d")

    try:
        if date_offset < 0:
            # Исторические данные
            url = (
                f"https://archive-api.open-meteo.com/v1/archive"
                f"?latitude={lat}&longitude={lon}"
                f"&start_date={date_str}&end_date={date_str}"
                f"&daily=temperature_2m_max,temperature_2m_min,weathercode,precipitation_sum,windspeed_10m_max"
                f"&timezone=auto"
            )
        else:
            # Текущий прогноз (сегодня или будущее)
            url = (
                f"https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat}&longitude={lon}"
                f"&daily=temperature_2m_max,temperature_2m_min,weathercode,precipitation_sum,windspeed_10m_max"
                f"&timezone=auto&forecast_days=16"
            )

        req = urllib.request.Request(url, headers={"User-Agent": "WeatherBot/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode())

        daily = data.get("daily", {})
        dates = daily.get("time", [])

        if date_str not in dates:
            return f"❌ Данные для {city} на {date_str} недоступны."

        idx = dates.index(date_str)
        tmax = daily["temperature_2m_max"][idx]
        tmin = daily["temperature_2m_min"][idx]
        wcode = daily.get("weathercode", [None])[idx]
        precip = daily.get("precipitation_sum", [None])[idx]
        wind = daily.get("windspeed_10m_max", [None])[idx]

        desc = _WMO_CODES.get(wcode, "—") if wcode is not None else "—"
        precip_str = f", осадки: {precip:.1f} мм" if precip is not None else ""
        wind_str = f", ветер: {wind:.0f} км/ч" if wind is not None else ""

        day_names = {0: "сегодня", -1: "вчера", 1: "завтра"}
        label = day_names.get(date_offset, f"через {date_offset} дней")

        return (
            f"🌡 Погода в {city} ({label}, {target.strftime('%d.%m.%Y')}):\n"
            f"  {desc}\n"
            f"  🌡 Температура: от {tmin:.0f}°C до {tmax:.0f}°C\n"
            f"  🌧 Осадки: {precip:.1f} мм{wind_str}"
        )

    except Exception as e:
        return f"❌ Ошибка получения погоды: {e}"


def _fetch_weather_range(city: str, days: int) -> str:
    """Получает прогноз на несколько дней."""
    coords = _geocode_city(city)
    if not coords:
        return f"❌ Не удалось найти город «{city}». Проверьте название."

    lat, lon = coords
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&daily=temperature_2m_max,temperature_2m_min,weathercode,precipitation_sum"
            f"&timezone=auto&forecast_days={min(days, 16)}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "WeatherBot/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode())

        daily = data.get("daily", {})
        dates = daily.get("time", [])
        lines = [f"📆 Прогноз для {city} на {days} дней:\n"]

        day_ru = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]
        for i in range(min(days, len(dates))):
            d = datetime.date.fromisoformat(dates[i])
            tmax = daily["temperature_2m_max"][i]
            tmin = daily["temperature_2m_min"][i]
            wcode = daily.get("weathercode", [None])[i]
            desc = _WMO_CODES.get(wcode, "—") if wcode is not None else "—"
            precip = daily.get("precipitation_sum", [None])[i]
            precip_str = f", {precip:.0f}мм" if precip else ""
            lines.append(
                f"  {day_ru[d.weekday()]} {d.strftime('%d.%m')}: "
                f"{tmin:.0f}…{tmax:.0f}°C, {desc}{precip_str}"
            )

        return "\n".join(lines)

    except Exception as e:
        return f"❌ Ошибка получения прогноза: {e}"


# ===========================================================================
# 4. ГОЛОСОВОЙ ВВОД / ВЫВОД
# ===========================================================================

class VoiceInput:
    """
    Захват голоса через SpeechRecognition + Google STT.
    Активация в консоли: введите * → запустится listen().
    """

    def __init__(self, language: str = "ru-RU"):
        self.language = language
        self._available = _VOICE_AVAILABLE
        if self._available:
            self._recognizer = sr.Recognizer()
            self._recognizer.pause_threshold = 0.8
            self._recognizer.energy_threshold = 300

    @property
    def available(self) -> bool:
        return self._available

    def listen(self) -> str | None:
        """Слушает микрофон, возвращает распознанный текст или None."""
        if not self._available:
            print("⚠️  Голосовой ввод недоступен.")
            print("   Установите: pip install SpeechRecognition pyaudio")
            return None

        print("🎤 Говорите... (завершите фразу — и остановится само)")
        try:
            with sr.Microphone() as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=0.3)
                audio = self._recognizer.listen(source, timeout=8, phrase_time_limit=12)

            text = self._recognizer.recognize_google(audio, language=self.language)
            print(f"   Распознано: «{text}»")
            return text

        except sr.WaitTimeoutError:
            print("   Время ожидания истекло.")
        except sr.UnknownValueError:
            print("   Не удалось распознать речь.")
        except sr.RequestError as e:
            print(f"   Ошибка сервиса распознавания: {e}")
        return None


class VoiceOutput:
    """Text-to-speech через pyttsx3."""

    def __init__(self, lang: str = "ru"):
        self._available = _VOICE_AVAILABLE
        self._lang = lang
        # Запоминаем id голоса при первом init, больше движок не храним
        self._voice_id: str | None = None
        if self._available:
            try:
                engine = pyttsx3.init()
                voices = engine.getProperty("voices")
                for v in voices:
                    if lang in (v.languages or []) or "russian" in v.name.lower():
                        self._voice_id = v.id
                        break
                engine.stop()
            except Exception:
                pass

    def speak(self, text: str) -> None:
        """
        pyttsx3 зависает после первого runAndWait() если переиспользовать
        один движок. Решение: создавать новый экземпляр на каждый вызов.
        """
        if not self._available:
            return
        clean = re.sub(r"[^\w\s\.,!?;:—\-\n]", "", text)
        if not clean.strip():
            return
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 155)
            engine.setProperty("volume", 0.9)
            if self._voice_id:
                engine.setProperty("voice", self._voice_id)
            engine.say(clean)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print(f"  ⚠️  TTS ошибка: {e}")


# ===========================================================================
# 5. КОНСОЛЬНЫЙ ОБРАБОТЧИК ВВОДА (текст + * для голоса)
# ===========================================================================

class InputHandler:
    """
    Единый обработчик ввода.
    * [Enter]  → голосовой ввод
    текст      → текстовый ввод
    """

    def __init__(self, voice_input: VoiceInput):
        self._voice = voice_input

    def get_input(self, prompt: str = "") -> tuple[str, str]:
        """Возвращает (текст, режим='text'|'voice')."""
        raw = input(prompt).strip()
        if raw == "*":
            result = self._voice.listen()
            return (result or "", "voice")
        return raw, "text"


# ===========================================================================
# 6. ГЛАВНЫЙ ОБРАБОТЧИК БОТА
# ===========================================================================

class WeatherBotHandler:
    """
    Центральный класс бота.

    Пример:
        bot = WeatherBotHandler()
        print(bot.handle("погода в Москве"))
        print(bot.handle("завтра в Казани"))
        print(bot.handle("расскажи анекдот"))

        # С голосом:
        text = bot.voice_input.listen()
        if text:
            response = bot.handle(text, mode="voice")  # озвучит ответ
    """

    def __init__(self):
        self.voice_input  = VoiceInput()
        self.voice_output = VoiceOutput()
        self._history: list[dict] = []
        self._stats: dict[str, int] = {}
        self._session_start = datetime.datetime.now()

    def handle(self, text: str, mode: str = "text") -> str:
        """
        Обрабатывает текст, возвращает строку-ответ.
        Если mode='voice' — дополнительно озвучивает.
        """
        if not text.strip():
            return "Не понял запрос. Попробуйте ещё раз."

        intent = classify_intent(text)
        city   = extract_city(text)

        self._history.append({
            "text": text,
            "intent": intent,
            "city": city,
            "time": datetime.datetime.now().strftime("%H:%M"),
        })
        if city:
            self._stats[city] = self._stats.get(city, 0) + 1

        response = self._dispatch(intent, text, city)

        # Озвучиваем всегда (если доступен TTS), либо явно в режиме voice
        if _VOICE_AVAILABLE:
            self.voice_output.speak(response)
        elif mode == "voice":
            self.voice_output.speak(response)

        return response

    def _dispatch(self, intent: str, text: str, city: str | None) -> str:
        handlers = {
            "weather":           self._handle_weather,
            "weather_tomorrow":  self._handle_weather_tomorrow,
            "weather_yesterday": self._handle_weather_yesterday,
            "weather_future":    self._handle_weather_future,
            "joke":              self._handle_joke,
            "greeting":          self._handle_greeting,
            "goodbye":           self._handle_goodbye,
            "time":              self._handle_time,
            "date":              self._handle_date,
            "stats":             self._handle_stats,
            "history":           self._handle_history,
            "help":              self._handle_help,
            "smalltalk":         self._handle_smalltalk,
            "unknown":           self._handle_unknown,
        }
        return handlers.get(intent, self._handle_unknown)(text, city)

    # --- Обработчики ---

    def _handle_weather(self, text: str, city: str | None) -> str:
        if city:
            print(f"  ⏳ Запрашиваю погоду в {city}…")
            return _fetch_weather(city, date_offset=0)
        return "🌤 В каком городе хотите узнать погоду? Например: «погода в Москве»"

    def _handle_weather_tomorrow(self, text: str, city: str | None) -> str:
        if city:
            print(f"  ⏳ Запрашиваю прогноз на завтра для {city}…")
            return _fetch_weather(city, date_offset=1)
        return "🌦 Укажите город. Например: «завтра в Казани»"

    def _handle_weather_yesterday(self, text: str, city: str | None) -> str:
        if city:
            print(f"  ⏳ Запрашиваю архивные данные для {city}…")
            return _fetch_weather(city, date_offset=-1)
        return "📅 Укажите город. Например: «погода вчера в Питере»"

    def _handle_weather_future(self, text: str, city: str | None) -> str:
        t = text.lower()
        m = re.search(r"(\d+)\s*дн", t)
        if m:
            days = int(m.group(1))
        elif "неделю" in t or "недел" in t:
            days = 7
        elif "выходны" in t or "суббот" in t or "воскресень" in t:
            days = 2
        elif "пятниц" in t:
            days = 3
        else:
            days = 5
        days = max(2, min(days, 16))

        if city:
            print(f"  ⏳ Запрашиваю прогноз на {days} дней для {city}…")
            return _fetch_weather_range(city, days)
        return "📆 Укажите город. Например: «прогноз на 5 дней в Москве»"

    def _handle_joke(self, text: str, city: str | None) -> str:
        return get_joke()

    def _handle_greeting(self, text: str, city: str | None) -> str:
        return random.choice([
            "👋 Привет! Спросите меня о погоде в любом городе.\n"
            "   Введите текст или * для голосового ввода.",
            "👋 Здравствуйте! Я помогу узнать погоду сегодня, завтра или на несколько дней.",
            "👋 Привет! Погода, анекдот, время — всё к вашим услугам!",
        ])

    def _handle_goodbye(self, text: str, city: str | None) -> str:
        return random.choice([
            "👋 До свидания! Хорошей погоды! ☀️",
            "👋 Пока! Возвращайтесь!",
            "👋 До встречи! Берегитесь дождя ☂️",
        ])

    def _handle_time(self, text: str, city: str | None) -> str:
        return f"🕐 Сейчас {datetime.datetime.now().strftime('%H:%M:%S')}"

    def _handle_date(self, text: str, city: str | None) -> str:
        now = datetime.datetime.now()
        days_ru   = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
        months_ru = ["января","февраля","марта","апреля","мая","июня",
                     "июля","августа","сентября","октября","ноября","декабря"]
        return (
            f"📅 Сегодня {days_ru[now.weekday()]}, "
            f"{now.day} {months_ru[now.month - 1]} {now.year} г."
        )

    def _handle_stats(self, text: str, city: str | None) -> str:
        if not self._stats:
            return "📊 Статистика пока пуста. Задайте несколько запросов о погоде!"
        lines = ["📊 Топ городов по запросам:"]
        for i, (c, cnt) in enumerate(
            sorted(self._stats.items(), key=lambda x: x[1], reverse=True)[:10], 1
        ):
            lines.append(f"  {i}. {c} — {cnt} запр.")
        return "\n".join(lines)

    def _handle_history(self, text: str, city: str | None) -> str:
        if not self._history:
            return "📜 История запросов пуста."
        lines = ["📜 Последние запросы:"]
        for i, item in enumerate(self._history[-10:][::-1], 1):
            city_str = f" ({item['city']})" if item.get("city") else ""
            lines.append(f"  {i}. [{item['time']}] {item['text']}{city_str}")
        return "\n".join(lines)

    def _handle_help(self, text: str, city: str | None) -> str:
        return (
            "ℹ️ Что я умею:\n"
            "  🌤  Погода сегодня     — «погода в Москве»\n"
            "  🌦  Погода завтра      — «завтра в Казани»\n"
            "  📅  Погода вчера       — «вчера в Питере»\n"
            "  📆  Прогноз на N дней  — «прогноз на неделю в Сочи»\n"
            "  😄  Анекдот            — «расскажи анекдот»\n"
            "  🕐  Время              — «который час»\n"
            "  📅  Дата               — «какое сегодня число»\n"
            "  📊  Статистика         — «топ городов»\n"
            "  📜  История            — «мои запросы»\n"
            "  🎤  Голос              — введите * и нажмите Enter"
        )

    def _handle_smalltalk(self, text: str, city: str | None) -> str:
        return random.choice([
            "😊 Всё отлично, спасибо! Чем могу помочь?",
            "🤖 Работаю в штатном режиме! Спрашивайте о погоде или анекдоте.",
            "😄 Настроение отличное — особенно когда нет дождя!",
            "🤖 Я AI Weather Bot — знаю о погоде всё, ну почти. Спрашивайте!",
        ])

    def _handle_unknown(self, text: str, city: str | None) -> str:
        return (
            "🤔 Не понял запрос. Попробуйте:\n"
            "  • «погода в Москве»\n"
            "  • «завтра в Казани»\n"
            "  • «расскажи анекдот»\n"
            "  • «помощь» — список всех команд"
        )


# ===========================================================================
# 7. КОНСОЛЬНЫЙ ИНТЕРФЕЙС
# ===========================================================================

def run_console():
    """
    Запуск в консоли.
    * [Enter]   → голосовой ввод
    текст       → текстовый ввод
    exit/quit/q → выход
    """
    bot     = WeatherBotHandler()
    handler = InputHandler(voice_input=bot.voice_input)

    print("=" * 55)
    print("  🌤 AI Weather Bot")
    print("=" * 55)
    voice_status = "✅ доступен (введите *)" if bot.voice_input.available else "❌ не установлен"
    ml_status    = "✅ ML-модель" if _USE_ML else "⚠️  keyword-режим"
    print(f"  Голосовой ввод : {voice_status}")
    print(f"  Классификатор  : {ml_status}")
    print("  Наберите 'помощь' для списка команд")
    print("=" * 55)

    while True:
        try:
            text, mode = handler.get_input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Выход.")
            break

        if not text:
            continue

        if text.lower() in ("exit", "quit", "q", "выход"):
            print("👋 До свидания!")
            break

        response = bot.handle(text, mode=mode)
        print(response)


if __name__ == "__main__":
    run_console()