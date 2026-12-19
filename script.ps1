$files = @(
    # Результаты экспериментов
    ".\reports\test_metrics.json",
    ".\reports\test_charcnn_report.csv",
    ".\reports\test_svm_report.csv",
    ".\reports\training_history.csv",
    ".\reports\baseline_metrics.json",
    ".\reports\baseline_report.csv",
    ".\reports\overlap_audit.csv",
    ".\reports\skipped_works.csv",
    ".\reports\work_split.csv",
    ".\reports\related_work_candidates.csv",

    # Подготовка данных и контроль качества
    ".\src\prepare_data.py",
    ".\src\build_vocab.py",
    ".\src\apply_grouped_split.py",
    ".\src\audit_overlap.py",

    # Модели и обучение
    ".\src\model.py",
    ".\src\train.py",
    ".\src\train_baseline.py",
    ".\src\evaluate_test.py",

    # Интеграция моделей и интерфейс
    ".\src\predict.py",
    ".\app.py",

    # Метаданные классов
    ".\data\processed\classes.json",
    ".\data\processed\label_to_idx.json"
)

# Дополнительно включаем остальные скрипты обучения, если они есть
$files += Get-ChildItem ".\src" -Filter "train*.py" -File |
    Select-Object -ExpandProperty FullName

$files = $files | Select-Object -Unique

$output = ".\reports\materials_for_report.txt"

$sections = foreach ($file in $files) {
    if (Test-Path -LiteralPath $file -PathType Leaf) {
        $content = Get-Content -LiteralPath $file -Raw -Encoding UTF8

        @"
============================================================
ФАЙЛ: $file
============================================================

$content
"@
    }
    else {
        @"
============================================================
ФАЙЛ: $file
============================================================

[ФАЙЛ НЕ НАЙДЕН]
"@
    }
}

$reportText = $sections -join "`r`n`r`n"

Set-Content -LiteralPath $output -Value $reportText -Encoding UTF8

Write-Host "`nМатериалы собраны:"
Write-Host (Resolve-Path $output)
Write-Host "Размер: $((Get-Item $output).Length) байт"