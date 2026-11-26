from pathlib import Path


def render(result, path: Path):
    policies = result["policies"]
    joint = policies["joint"]
    baseline = policies["confidence"]

    def pct(x):
        return "—" if x is None else f"{100*x:.2f}%"

    def entry(row):
        return f"{row['accepted']}/{row['n']} ({pct(row['rate'])})"

    passed = "достигнута" if joint["meets_micro_goal"] else "не достигнута"
    lines = [
        "# Перенос маршрутизатора на списки Debian",
        "",
        f"Цель micro ≤20% для двухступенчатого режима {passed}. Ложные маршрутизации составили "
        f"{joint['accepted']}/{joint['n']} ({pct(joint['micro'])}). При равном весе каждого "
        f"непустого списка доля составила {pct(joint['macro'])}.",
        "",
        "Все пять адресатов отсутствуют среди классов модели. Каждое решение route ошибочно. "
        "Знаменатель — число уникальных нормализованных тем после исключений. "
        "Цели покрытия ≥70% и ошибки среди принятых ≤10% относятся к известным адресатам "
        "и на этой выборке не оцениваются.",
        "",
        "| Список | Только уверенность | Уверенность и сходство |",
        "|---|---:|---:|",
    ]
    for name, row in joint["by_list"].items():
        lines.append(f"| {name} | {entry(baseline['by_list'][name])} | {entry(row)} |")
    lines.extend([
        f"| **Micro** | {baseline['accepted']}/{baseline['n']} ({pct(baseline['micro'])}) "
        f"| {joint['accepted']}/{joint['n']} ({pct(joint['micro'])}) |",
        f"| **Macro** | {pct(baseline['macro'])} | {pct(joint['macro'])} |",
        "",
        "## Состав выборки",
        "",
        "Первые три списка заранее выбраны как тематически близкие к классам W3C, "
        "debian-python и debian-boot — как более далёкие. В заголовке месячного индекса "
        "Debian одна группа может объединять несколько писем. Единица исходного подсчёта — "
        "заголовок группы. Для истории взяты январь–декабрь 2025, для оценки — "
        "январь–сентябрь 2026. [Архив Debian](https://lists.debian.org/)",
        "",
        "| Список | Доступно месяцев 2025 / 2026 | Заголовки 2026 | Пустые | Совпали с W3C "
        "| Совпали с 2025 | В нескольких списках | Повторы в списке | Осталось |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    missing = []
    for name, c in result["flow"].items():
        months = result["availability"][name]
        coverage = [sum(m.startswith(y) and s == 200 for m, s in months.items()) for y in ("2025","2026")]
        values = [c.get(k, 0) for k in ("headings","empty","w3c","history","cross_list","repeats","retained")]
        lines.append(f"| {name} | {coverage[0]}/12 · {coverage[1]}/9 | " + " | ".join(map(str,values)) + " |")
        missing.extend(f"{name} {m} (HTTP {s})" for m,s in months.items() if s != 200)
    lines.extend(["", "Отсутствующие месячные индексы — " + (", ".join(missing) or "пропусков нет") + ".",
        "", "Сравнение с W3C использует зафиксированные контрольными суммами исторический корпус, "
        "open-set и дополнительную панель W3C. История Debian объединяет все пять списков. "
        "Исключения в таблице применены слева направо. Дедупликация использует точное совпадение "
        "после redact и clean_subject. Близкие по смыслу переформулировки могут сохраниться.",
        "", "## Воспроизведение",
        "", "Из каталога email-routing на Mac с локальными моделями, данными и снимком W3C:",
        "", "```sh", ".venv/bin/python -B independent-mail/test_control.py",
        ".venv/bin/python -B independent-mail/control.py", "```",
        "", "Флаг `--collect` загружает недостающие месячные индексы в приватный "
        "`data/debian-subjects/`. По умолчанию запуск офлайн. Скрипт сверяет файлы с "
        "`snapshot.json` и проверяет версии модели и входов из `protocol.json`. "
        "Для каждого ключа вызывается замороженный SubjectRouter.predict с порогами уверенности "
        "0.58 и сходства 0.5233131647109985. Базовое решение следует из уверенности того же вызова. "
        "Проценты описывают пять выбранных списков и доступные периоды.", ""])
    path.write_text("\n".join(lines))
