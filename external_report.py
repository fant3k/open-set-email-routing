"""Render the separate external validation report from aggregate counts."""
from collections import Counter
import json
from external_collect import DIR, CACHE

def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"

def span(x):
    return " … ".join(map(pct, x))

def main():
    data = json.loads((DIR / "aggregates.json").read_text())
    protocol = json.loads((DIR / "protocol.json").read_text())
    policies = data["policies"]
    joint = policies["two_stage"]
    report = ["# Внешний стресс-тест почтового маршрутизатора",
        "", "Январь–сентябрь 2026. Единица наблюдения — уникальная нормализованная тема. "
        "Автомаршрутизация любой темы новой рассылки считается ложным принятием. "
        "Это проверка принадлежности к рассылке: часть тем может подходить нескольким адресатам.", "",
        "## Проверка прежней цели", "",
        "Цель требует одновременно охвата известных тем ≥70%, доли ошибок среди принятых известных тем ≤10% "
        "и ложного принятия новых тем по micro ≤20%. Для macro каждая непустая новая рассылка получает одинаковый вес.", "",
        "| Правило | Охват известных | Ошибки среди принятых известных | Ложное принятие micro | Macro | Цель |",
        "|---|---:|---:|---:|---:|---|"]
    for name, policy in policies.items():
        k, u = policy["known"], policy["unseen"]
        report.append(f"| {name} | {k['accepted']}/{k['n']} ({pct(k['coverage'])}) | "
                      f"{k['errors']}/{k['accepted']} ({pct(k['risk'])}) | "
                      f"{u['accepted']}/{u['n']} ({pct(u['micro'])}) | {pct(u['macro'])} | "
                      f"{'да' if policy['meets_all_targets'] else 'нет'} |")
    largest, group = max(joint["by_list"].items(), key=lambda item:item[1]["n"])
    without = joint["leave_one_out"][largest]
    active = sum(group["n"] > 0 for group in joint["by_list"].values())
    report.extend(["", f"После отбора представлены {active} из {len(protocol['lists'])} новых рассылок. "
        f"На самую крупную ({largest}) приходится {group['n']}/{joint['unseen']['n']} тем. "
        f"Если её исключить, ложное принятие двухступенчатого правила по micro составит {pct(without['micro'])}."])
    report.extend(["", "## Новые рассылки", "",
        "В трёх последних столбцах — количество ложно принятых тем и их доля от n после исключений. "
        "Нулевой знаменатель исключается из macro и обозначен прочерком.", "",
        "| Рассылка | Индексы 2025 / 2026 | Заголовки 2026 | n | Confidence | Matched confidence | Confidence + similarity |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for name in protocol["lists"]:
        periods = json.loads((CACHE/name/"periods.json").read_text())
        years = Counter(p[:4] for p in periods)
        hit = [p["by_list"][name] for p in policies.values()]
        cells = " | ".join(f"{h['accepted']} ({pct(h['rate'])})" for h in hit)
        raw = data["flow"].get(name, {}).get("headings",0)
        report.append(f"| {name} | {years['2025']} / {years['2026']} | {raw} | {hit[0]['n']} | {cells} |")
    report.extend(["", "## Чувствительность к составу панели", "",
        "Интервалы — 2,5-й и 97,5-й процентили 10 000 парных бутстрэп-выборок рассылок с возвращением "
        "(seed 2026). При каждом повторе micro пересчитывается из сумм. Leave-one-list-out исключает одну "
        "непустую рассылку из уже очищенной панели. Интервалы отражают состав панели, а выбор рассылок был целевым.", "",
        "| Правило | Micro, 95% | Macro, 95% | Micro, диапазон при исключении одной | Macro, диапазон |",
        "|---|---:|---:|---:|---:|"])
    for name, p in policies.items():
        b = p["bootstrap95"]
        ranges = []
        for metric in ("micro","macro"):
            rates = [v[metric] for v in p["leave_one_out"].values()]
            ranges.append(span([min(rates), max(rates)]))
        report.append(f"| {name} | {span(b['micro'])} | {span(b['macro'])} | {' | '.join(ranges)} |")
    report.extend(["", "Парная разность ложного принятия (двухступенчатое правило минус контроль), в процентных пунктах:", ""])
    for control, deltas in data["two_stage_minus_control"].items():
        entries = []
        for k,d in deltas.items():
            lo, hi = d["ci95"]
            entries.append(f"{k} {100*d['estimate']:+.1f} [95%: {100*lo:+.1f}, {100*hi:+.1f}]")
        report.append(f"- {control} — " + ", ".join(entries))
    flow = Counter()
    for f in data["flow"].values():
        flow.update(f)
    report.extend(["", "## Отбор и воспроизведение", "",
        f"Из {flow['headings']} заголовков 2026 года по всей панели исключено последовательно: "
        f"{flow['empty']} пустых после нормализации, {flow['historical']} совпадений с историей, "
        f"{flow['cross_list']} заголовков с ключом в нескольких списках, {flow['repeats']} повторов внутри списка. "
        f"Осталось {flow['retained']} тем. Исходные три неизвестные рассылки участвуют в выявлении совпадений, "
        "внешние метрики считаются только по новым рассылкам. Нормализация проекта удаляет, в частности, "
        "квадратные скобки с содержимым, префиксы ответов и отдельные числа. Одинаковый ключ служит "
        "приближением к кросспосту и может объединить разные обсуждения.", "",
        "История содержит исходный корпус 2012–2025 и индексы 2025 года для неизвестных рассылок. "
        "Для нового сбора использованы только перечни периодов и страницы subject.html публичного архива W3C. "
        "Снимок хранит заголовки с замаскированными адресами и ссылками.", "",
        "Список групп, правила, пороги и SHA-256 моделей сохранены в protocol.json. До вычисления прогнозов "
        "исправлен адрес GPU-группы: public-webgpu вернул 404, каноническое имя — public-gpu. Исходная запись "
        "сохранена в protocol.original.json. Confidence использует исходный порог, matched_confidence — "
        "порог, подобранный ранее по охвату на известной валидационной выборке 2024 года. Two_stage требует "
        "исходный confidence и достаточную косинусную близость к тренировочной теме предсказанного класса.", "",
        "Прогон выполнен на macOS arm64, Python 3.14.7, с версиями библиотек из requirements.txt. " , "",
        "Команды из email-routing на Mac (локальная .venv). При наличии снимка сборщик только проверяет хеши. "
        "Расчёт работает офлайн, перечень результатов по каждому исключённому списку находится в aggregates.json.", "",
        "```sh", ".venv/bin/python external_collect.py",
        "OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false .venv/bin/python external_eval.py",
        ".venv/bin/python external_report.py", "```", ""])
    (DIR/"REPORT.md").write_text("\n".join(report))

if __name__ == "__main__":
    main()
