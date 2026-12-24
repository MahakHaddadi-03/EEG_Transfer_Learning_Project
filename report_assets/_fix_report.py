from pathlib import Path
p=Path('report_assets/report_facts.md'); s=p.read_text(encoding='utf-8')
repls={
'- وضعیت `git status --short`: خالی بود؛ گزارش و دارایی‌های آن بعداً در `report_assets/` ساخته شده‌اند و وضعیت Git پس از ایجاد، در این گزارش دوباره سنجیده نشده است.':'- وضعیت اولیهٔ `git status --short` در بررسی آغازین خروجی تغییر/فایل جدید نشان نداد. در بررسی پایانی، علاوه بر `?? report_assets/` تغییرات/فایل‌های زیر هم دیده شدند: `M app.py`, `M requirements.txt`, `M src/selector_eval.py`, `M tests/test_dashboard.py`, `M tests/test_selector_eval.py`, و untrackedهای `dashboard.patch`, `experiments.zip`, `experiments/`, `fixes.patch`. من این فایل‌ها را ویرایش نکرده‌ام و علت پیدایششان را نمی‌توانم تعیین کنم.',
'`src/data_loading.py:...`':'`src/data_loading.py:44-47`',
'`src/openbmi_preprocessing.py:3-11,110-...`':'`src/openbmi_preprocessing.py:3-11,110-129`',
'`app.py:16, selector_families()` در خطوط 50–58':'`app.py:16,52-58`',
'`src/cov_uda.py:50-53,270-...`':'`src/cov_uda.py:50-53,270-272`',
'**نقل D11:**':'**محتوای D11 (متن فایل با علامت ±):**',
'`src/agent_graph.py:69-...` و UI `app.py:...`':'`src/agent_graph.py:74-80,360-398` و UI `app.py:120-145`',
'`src/agent_graph.py:...`':'`src/agent_graph.py:283-288`',
'`README.md:...`':'`README.md:25-30`',
'فایل per-subject EEGNet در `outputs/stage5_eegnet_full/fold_results_eegnet.csv`; CSP+LDA در `outputs/stage4_csp_lda/fold_results_rejected-exclude_reg-none.csv`. **OpenBMI EEGNet: NOT FOUND**. `stage5_eegnet/` دیگر خروجی ناقص‌تر دارد؛ جدول بالا از `_full` انتخاب شد چون همان‌جا ۹ نفر کامل ثبت شده‌اند. جدول EEGNet per-subject و CSP+LDA per-subject در پوشهٔ report_assets جداگانه کپی نشده‌اند؛ فایل‌های مرجع بالا مستقیماً داخل outputs هستند.':'فایل per-subject EEGNet در `outputs/stage5_eegnet_full/fold_results_eegnet.csv`; CSP+LDA در `outputs/stage4_csp_lda/fold_results_rejected-exclude_reg-none.csv`. کپی‌ها: [eegnet_bci2a_per_subject.csv](eegnet_bci2a_per_subject.csv), [csp_lda_bci2a_per_subject.csv](csp_lda_bci2a_per_subject.csv). **OpenBMI EEGNet: NOT FOUND**. `stage5_eegnet/` خروجی ناقص‌تری دارد؛ summary بالا از `_full` انتخاب شد چون ۹ نفر کامل ثبت شده‌اند.',
'فایل آن split-half oracle statistic به نام `split_half_oracle_mean_ba` ندارد.':'summary آن split-half statistic درخواستی را ندارد.',
}
for a,b in repls.items():
 if a not in s: print('NOT REPLACED:',a)
 s=s.replace(a,b)
s=s.replace('library کامل `cov_uda.PREDICTORS` شامل ۹ ترکیب none/EA/RA × none/mean/CORAL و strategyهای افزوده است؛ فهرست پایه', 'library کامل `cov_uda.PREDICTORS` شامل ۹ ترکیب none/EA/RA × none/mean/CORAL و strategyهای افزوده است؛ فهرست پایه')
s=s.replace('Kappa تابع توافق فراتر از شانس است؛ label آن در UI، نه توضیح فرمولی، موجود است', 'Kappa به‌عنوان معیار توافق تعدیل‌شده با توافق تصادفی استفاده می‌شود، اما توضیح معنای فرمولی در خود UI **NOT FOUND**')
s=s.replace('این یک ناسازگاری ارجاع مستند/کد است.', 'این یک ناسازگاری ارجاع مستند/کد است.')
s=s.replace(' - **OpenBMI EEGNet: NOT FOUND**.', ' - **OpenBMI EEGNet: NOT FOUND**.')
s=s.replace('## 13. ناسازگاری‌ها و چیزهای نامعلوم\n', '## 13. ناسازگاری‌ها و چیزهای نامعلوم\n\n- Commentهای `src/cov_uda.py:274-304` به decision number اشتباه اشاره می‌کنند: ensemble comment به D16 اشاره کرده، درحالی‌که D16 تصمیم Cross-dataset Selector است؛ comment strategy-family به D17 اشاره کرده، درحالی‌که D17 اختیار پژوهشگر را ثبت می‌کند.\n')
s=s.replace('## 11. CSVهای داده برای رسم\n', '## 11. CSVهای داده برای رسم\n')
p.write_text(s,encoding='utf-8')
