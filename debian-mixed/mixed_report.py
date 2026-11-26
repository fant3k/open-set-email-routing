from archive import HERE, NAMES, P


def pct(value):
    return "—" if value is None else f"{100*value:.1f}%"


def interval(bounds):
    return "—" if bounds is None else "–".join(pct(x) for x in bounds)


def fraction(r, metric):
    if metric == "coverage":
        k,n = r["accepted"],r["n"]
    else:
        k,n = r["errors"],r["accepted"]
    return f'{k}/{n} ({pct(r[metric])})'


def render(r):
    joint = r["policies"]["joint"]
    known, unseen, mixed = [joint[k] for k in ("known","unseen","mixed")]
    lines = ["# Переобучение почтового маршрутизатора на Debian", "",
             f'Двухступенчатый режим выполнил **{sum(joint["goals"])}/3** исходных критериев. '
             f'В наблюдаемой смеси неизвестные назначения составили {unseen["n"]}/{mixed["n"]} '
             f'({pct(unseen["n"]/mixed["n"])}). Из всех автоматически направленных тем '
             f'ошибочными были {fraction(mixed,"risk")}.', "",
             "| Критерий | Двухступенчатый режим | 95% интервал по спискам | Цель |",
             "|---|---:|---:|---|"]
    for i,(label,g,metric) in enumerate([("Покрытие известных ≥70%","known","coverage"),
                                       ("Ошибка среди принятых известных ≤10%","known","risk"),
                                       ("Ложный приём неизвестных ≤20%","unseen","coverage")]):
        ci = r["joint_bootstrap"][g][metric]["ci"]
        lines.append(f"| {label} | {fraction(joint[g],metric)} | {interval(ci)} | "
                     + ("да" if joint["goals"][i] else "нет") + " |")
    lines.extend(["", "| Режим | Покрытие известных | Ошибка принятых известных | Приём неизвестных "
                  "| Покрытие смеси | Ошибка принятых в смеси |", "|---|---:|---:|---:|---:|---:|"])
    for k,mode in [("joint","Уверенность + сходство"),("confidence","Только уверенность"),
                   ("matched","Уверенность при согласованном покрытии validation"),("refer_all","Все на проверку")]:
        data = r["policies"][k]
        cols = [fraction(data[g],m) for g,m in [("known","coverage"),("known","risk"),
                ("unseen","coverage"),("mixed","coverage"),("mixed","risk")]]
        lines.append("| " + " | ".join([mode,*cols]) + " |")
    lines.extend(["", "## Разбивка по адресатам", "",
          "Для каждого списка приведены результаты двухступенчатого режима. У неизвестных "
          "адресатов каждый приём ошибочен. В скобках после доли указан 95% интервал Уилсона.", "",
          "| Список | Статус | Train | Val | Принято / test | Доля (95% ДИ) "
          "| Ошибки / принято | Ошибка (95% ДИ) |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    for name in NAMES:
        d = joint["by_list"][name]
        status = "известный" if name in P["known"] else "неизвестный"
        tr,val = (r["flow"][s][name].get("used",0) for s in ("train","validation"))
        lines.append(f'| {name} | {status} | {tr} | {val} | {d["accepted"]}/{d["n"]} | '
                     f'{pct(d["coverage"])} ({interval(d["coverage_ci"])}) | {d["errors"]}/{d["accepted"]} | '
                     f'{pct(d["risk"])} ({interval(d["risk_ci"])}) |')
    t = r["thresholds"]
    v = r["validation"]
    lines.extend(["", f'При равном весе списков покрытие известных составило {pct(known["macro_coverage"])}, '
                  f'средняя определённая ошибка принятых известных — {pct(known["macro_risk"])}, '
                  f'ложный приём неизвестных — {pct(unseen["macro_coverage"])}.',"",
                  "## Данные и калибровка", "",
                  "Обучение охватывает 2022–2024 годы, калибровка — 2025 год, тест — январь–сентябрь "
                  "2026. Единица наблюдения — новая тема из публичного месячного индекса. "
                  "Обучение ограничено 1000 темами на известный список по SHA-256. Валидация и тест "
                  "содержат все подходящие темы. Пересечение семейств с историей исключено до ограничения "
                  "обучения. Внутри периода исключены межсписочные семейства, повторы одного списка объединены. "
                  "Семейства учитывают перестановки слов и вариации числовых токенов. "
                  "Это приближение может объединить разные темы или пропустить переформулировку. "
                  "[Публичный архив Debian](https://lists.debian.org/)", "",
                  "| Период | Заголовки | Пустые | Из истории | Кросспосты | Только история "
                  "| Точные повторы | Близкие повторы | Сверх лимита | Использовано |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for s,flows in r["flow"].items():
        vals = [sum(d.get(k,0) for d in flows.values()) for k in
                ("indexed","empty","historical","cross_list","historical_only","exact_repeat",
                 "near_repeat","cap_excluded","used")]
        lines.append("| " + " | ".join(map(str,[s,*vals])) + " |")
    lines.extend(["", f'Недоступные месячные индексы — {len(r["missing"])} из 456 '
                  "(перечень и HTTP-коды в aggregates.json).",
                  "", f'Словные и символьные TF-IDF с логистической регрессией переобучены на известных '
                  f'адресатах. Порог уверенности {t["confidence"]:.2f} выбран по известной validation '
                  'на сетке 0,50–0,99 при ≥50 принятых и верхней односторонней границе Уилсона ≤10%. '
                  f'Порог сходства ({t["similarity"]}) — нижний дециль ближайшего косинусного сходства '
                  'с обучающей темой предсказанного класса среди прошедших порог уверенности. '
                  f'Согласованный порог уверенности {t["matched"]:.6f}. Принято на validation '
                  f'{v["confidence"]["accepted"]}, {v["joint"]["accepted"]} и {v["matched"]["accepted"]} '
                  f'из {v["joint"]["n"]} для базового, двухступенчатого и согласованного режимов.', "",
                  "Интервалы в первой таблице получены из 10 000 повторных выборок списков с возвращением "
                  "внутри двух групп, seed 41. В каждой группе всего четыре списка. Интервалы по отдельным "
                  "спискам описательны и не учитывают остаточную зависимость тем. Доли относятся к новым "
                  "темам восьми выбранных списков, их нельзя напрямую переносить на весь поток писем Debian.",
                  "", "## Воспроизведение на Mac", "", "Из каталога email-routing с локальным MiniLM:", "",
                  "```sh", ".venv/bin/python -B debian-mixed/archive.py --collect",
                  ".venv/bin/python -B debian-mixed/test_mixed.py",
                  "OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B debian-mixed/evaluate.py",
                  "```", "", "При наличии кэша первый шаг можно пропустить. Оценка работает офлайн, проверяет "
                  "контрольные суммы модели, кода исходного рецепта и архивного снимка.", ""])
    (HERE/"REPORT.md").write_text("\n".join(lines))
