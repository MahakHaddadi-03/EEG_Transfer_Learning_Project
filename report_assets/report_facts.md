# گزارش واقعیت‌های پروژه برای پایان‌نامه

این فایل بر اساس کد، مستندات، فایل‌های خروجی موجود و محیط `eeg-project` تهیه شده است؛ گزارش پایان‌نامه نیست. ارجاع‌ها به مسیر نسبی و شماره‌خط فایل داخل مخزن هستند. اعداد نتایج اعشاری‌اند و به‌صورت Balanced Accuracy گزارش می‌شوند، مگر آنکه ستون دیگری ذکر شده باشد.

## 1. وضعیت مخزن

- Remote: `https://github.com/MahakHaddadi-03/EEG_Transfer_Learning_Project.git` (خروجی `git remote -v`). شاخه: `main`. پنج commit اخیر: `222e490`, `4d128b7`, `cfba4ae`, `8f5e1f0`, `1555535` (خروجی `git log -5 --oneline`).
- وضعیت اولیهٔ `git status --short` در بررسی آغازین خروجی تغییر/فایل جدید نشان نداد. در بررسی پایانی، علاوه بر `?? report_assets/` تغییرات/فایل‌های زیر هم دیده شدند: `M app.py`, `M requirements.txt`, `M src/selector_eval.py`, `M tests/test_dashboard.py`, `M tests/test_selector_eval.py`, و untrackedهای `dashboard.patch`, `experiments.zip`, `experiments/`, `fixes.patch`. من این فایل‌ها را ویرایش نکرده‌ام و علت پیدایششان را نمی‌توانم تعیین کنم.
- `_check_resume_compatible`: بله، `src/selector_eval.py:219-231`.
- `selection_summary` و `outcome_note`: بله، هر دو در `app.py:71-92`.
- `_kappa_text`: بله، `app.py:66-69`.
- وجود `streamlit` و `pytest` در `requirements.txt`: بله، `requirements.txt:14-15`؛ نسخه‌های مشخص‌شده در فایل نیستند.
- `pytest -q`: ۷ خطای جمع‌آوری آزمون و ۲ هشدار. همهٔ ۷ خطا هنگام import کردن MNE به `PermissionError` برای `C:\Users\user\.mne\mne-python.json` رسیدند؛ pytest نتوانست آزمون‌ها را اجرا کند. دو هشدار نیز مربوط به ناتوانی در نوشتن cache در `.pytest_cache` بود. این اجرا نتیجهٔ قبولی/ردی آزمون‌های عملکردی نمی‌دهد.

## 2. مجموعه‌داده و پیش‌پردازش

| موضوع | BCI IV-2a | OpenBMI |
|---|---|---|
| تعداد افراد | ۹، شناسه‌های A01–A09؛ `src/cov_uda.py:584-586` | ۵۴، شناسه‌های S01–S54؛ `src/cov_uda.py:588-590` |
| کانال ورودی | ۲۲ EEG از ۲۵ کانال (۳ EOG حذف می‌شوند). نام همهٔ ۲۲ کانال به‌صورت یک فهرست ثابت در کد مشخص نشده؛ موقعیت‌های کنترل‌شده: Fz, C3, Cz, C4, Pz؛ `src/preprocessing.py:34-40,53-65` | ۶۲ EEG، نام‌های دقیق در ماتریس/فایل پردازش‌شده است و فهرست ثابتی در کد preprocessing درج نشده؛ `src/openbmi_preprocessing.py:3-6,41-45` |
| نرخ نمونه‌برداری | ۲۵۰ Hz ورودی و خروجی؛ `src/data_loading.py:44-47` مقدار ثابت مورد انتظار است و `src/preprocessing.py:199-201,226-235` نرخ را حفظ می‌کند. | ورودی ۱۰۰۰ Hz؛ خروجی ۲۵۰ Hz با نگه‌داشتن هر چهارمین نمونه؛ `src/openbmi_preprocessing.py:3-11,110-129`، تنظیم خروجی `configs/preprocessing_openbmi.json:2-7`. |
| کلاس‌های نتایج | **۲ کلاس**: چپ/راست، برچسب‌های 0/1. پیاده‌سازی‌های نهایی BCI strategy نتایج را با `BINARY_CLASSES` می‌سازند؛ `src/cov_uda.py:400-417`; انتخاب چهارکلاسه صرفاً تصمیم ثانویهٔ D02 است (`docs/decisions.md:10`). خلاصه‌های موجود BCI دارای ۹ فرد و خروجی binary هستند. | ۲ کلاس: left/right، label 0/1؛ `src/openbmi_preprocessing.py:41-45,74-91`. |
| رویداد/برچسب | cueهای GDF: 769=left, 770=right, 771=feet, 772=tongue و 783=unlabeled؛ `src/preprocessing.py:39-40`. | class names از MATLAB خوانده و فقط `left`/`right` پذیرفته می‌شوند؛ `src/openbmi_preprocessing.py:74-91`. |
| پنجره و فیلتر | 0.5 تا 2.5 ثانیه بعد از cue؛ 8–30 Hz zero-phase FIR در هر قطعهٔ بین شکاف‌ها؛ `configs/preprocessing_bci2a.json:5-8`, `src/preprocessing.py:104-132,217-224`. | همان پنجره و فیلتر 8–30 Hz؛ سپس decimation از 1000 به 250؛ `configs/preprocessing_openbmi.json:2-7`, `src/openbmi_preprocessing.py:8-18`. |
| Notch/reference | notch جداگانه در تصمیم D09 رد شده؛ `docs/decisions.md:17`. مرجع EEG به نام مرجع‌گذاری الکترود (مثلاً CAR) در کد/config پیدا نشد. | notch و روش مرجع‌گذاری در config/code ذکر نشده؛ **NOT FOUND**. |
| رد/آرتیفکت | همهٔ trials و پرچم رد در preprocess حفظ می‌شود (`src/preprocessing.py:1-10,163-169`). مدل اصلی rejected را از train/test حذف می‌کند (`docs/decisions.md:21-22`; `src/cov_uda.py:400-417`). آستانه max-abs-µV برای این داده وجود ندارد؛ **NOT FOUND**. | rejected همه False و رد خودکار ندارد (`src/openbmi_preprocessing.py:13-18`). threshold در تحلیل حساسیت اختیاری CLI است و مقدار پیش‌فرض `None` است؛ `src/cov_uda.py:427-436,576-581`. فایل خروجی به نام `maxabs500` هم موجود است، اما مقدار پیش‌فرض نیست.
| تعداد آزمون/فرد/جلسه | پروتکل GDF استاندارد: 288 trial/session مستند در `agent_briefing.md:89-98`; خروجی مدل binary/rejected-exclude משתנה برحسب فرد. | 100 train + 100 test phase هر session = 200 trial/session؛ `src/openbmi_preprocessing.py:3-6`; `src/cov_uda.py:430-434`.
| نقش جلسه‌ها | Sourceها: T؛ target adaptation بدون label: T؛ target test: E؛ `docs/decisions.md:14-15`. | Source و target adaptation: Session 1؛ target test: Session 2؛ `docs/decisions.md:27`, `src/cov_uda.py:430-434,463-466`.
| حذف افراد | حذف فرد ثابت در کد ارزیابی پیدا نشد؛ **NOT FOUND**. آزمون LOSO برای تمام ۹ نفر در summaryها ثبت است. | حذف فرد ثابت در کد ارزیابی پیدا نشد؛ **NOT FOUND**. Summary اصلی ۵۴ نفر دارد.

مواردی که کد آن‌ها را مستقیماً تأیید نمی‌کند: همهٔ نام کانال‌های هر دو دیتاست به‌صورت فهرست literal در source ذکر نشده؛ شمار trial واقعی بعد از رد برای هر فرد/session به manifest/CSV وابسته است. دربارهٔ PhysioNet، `docs/decisions.md:11` و `agent_briefing.md:161-171` می‌گویند بررسی شده ولی وارد ارزیابی جاری نشده؛ دلایل مطرح‌شده تفاوت پروتکل/ساختار run، تطبیق کانال و قطعه‌بندی‌اند و یک علت یگانهٔ قطعی ثبت نشده است. در docs/code بررسی‌شده، دیتاست دیگری که آزمایش و سپس حذف شده باشد پیدا نشد.

## 3. کتابخانهٔ استراتژی و خروجی‌ها

- Selector نسخهٔ اول: `FAMILIES = (none, ea, ra)`، `src/selector_eval.py:52`.
- نسخهٔ دوم: در summaryهای `outputs/cov_uda_B/` خانواده‌ها `(none, ea, ea_near, ts_ra)` ثبت شده‌اند؛ پیش‌فرض نسخهٔ اجرایی عامل نیز همین است: `src/agent_graph.py:364,412,450,505`.
- `app.py` در conservative mode از `(none, ea, ea_near, ts_ra)` استفاده می‌کند (`app.py:16,52-58`). فهرست کامل ثبت‌شدهٔ `cov_uda.PREDICTORS`: `none, ea, ra, mean, ea+mean, ra+mean, coral, ea+coral, ra+coral, ens_all, ens_ea_ra, vote_all, ea_near, ts_ea, ts_ra`؛ خانوادهٔ پایه `src/cov_uda.py:50-53,270-272`، ensembleها `:274-294` و افزوده‌ها `:300-308,370-378`. dashboard در fixed mode همهٔ predictorها و در conservative mode فقط چهار family بالا را نشان می‌دهد (`app.py:52-58`).
- فایل‌های خروجی موجود با اندازه، زمان تغییر و tag/command قابل استنباط در [outputs_inventory.csv](outputs_inventory.csv) فهرست شده‌اند. `outputs/` شامل زیرپوشه‌های baseline، stage، Selector و headroom است. فایل‌های CSV متادیتای فرمان ندارند؛ در inventory برای آن‌ها `NOT FOUND` آمده. Tag JSONها از داخل JSON یا نام فایل برداشت شده است. این inventory در زمانی که تهیه شد همهٔ فایل‌های موجود زیر `outputs/` را ثبت می‌کند.

دو نسخهٔ Nested Selector:

| نسخه و خروجی | BCI IV-2a | OpenBMI |
|---|---|---|
| v1، `none/ea/ra`، `outputs/cov_uda_selector/selector_summary_*.json` | Ridge 0.6877، Boosting 0.6719، conservative **NOT FOUND**؛ fixed EA 0.6991، oracle 0.7311 (headroom +0.0320). | Ridge 0.6735، Boosting 0.6731، conservative **NOT FOUND**؛ fixed EA 0.6735، oracle 0.6770 (headroom +0.0035). |
| v2، `none/ea/ea_near/ts_ra`، `outputs/cov_uda_B/selector_summary_*.json` | Ridge 0.7105, Boosting 0.6671, conservative **NOT FOUND** در summary full؛ fixed EA 0.6991, fixed-best-train 0.7144, oracle 0.7505 (+0.0514). | Ridge 0.6638, Boosting 0.6643, conservative **NOT FOUND** در full summary؛ fixed EA 0.6735, fixed-best-train 0.6729, oracle 0.7110 (+0.0375). |
| v2 OpenBMI تحلیل conservative | برای BCI در خروجی summary جداگانه‌ای که بررسی شد **NOT FOUND**. | Summary توسعه‌ای محدود به ۴۰ فرد (`selector_summary_openbmi_both_beh_dev.json`, split=dev): conservative 0.6676؛ conservative_beh 0.6703؛ fixed EA 0.6721؛ oracle 0.7134 (+0.0413). این ۴۰ فرد را با ۵۴ فرد summary اصلی یکی نگیرید. |

این اعداد از JSONهای مشخص‌شده‌اند، نه اجرای تازه. `outputs/headroom/` دارای summary `openbmi_both` با همان چهار family است؛ summary آن split-half statistic درخواستی را ندارد. بنابراین split-half headroom عددی برای هیچ‌یک **NOT FOUND** است؛ oracle-per-subject عددهای بالا جایگزین split-half نیستند. فایل‌های خروجی اصلی به‌طور خاص در [outputs_inventory.csv](outputs_inventory.csv) آمده‌اند. فایل‌های استراتژی per-subject نسخه v2 و nested outcomes/descriptorها برای هر دو دیتاست به‌ترتیب در CSVهای داخل این پوشه صادر شده‌اند.

فرمان‌های بازتولید لازم اگر خروجی/گزارش از دست رفته باشد (اجرا نشده‌اند):

```powershell
# v1: none / ea / ra
python -m src.cov_uda --dataset bci2a --strategies none ea ra --save-predictions --out-dir outputs/cov_uda_selector
python -m src.selector_eval prepare --dataset bci2a --families none ea ra --out-dir outputs/cov_uda_selector
python -m src.selector_eval evaluate --tag bci2a_exclude --families none ea ra --out-dir outputs/cov_uda_selector
python -m src.cov_uda --dataset openbmi --strategies none ea ra --save-predictions --out-dir outputs/cov_uda_selector
python -m src.selector_eval prepare --dataset openbmi --families none ea ra --out-dir outputs/cov_uda_selector
python -m src.selector_eval evaluate --tag openbmi_both --families none ea ra --out-dir outputs/cov_uda_selector

# v2: none / ea / ea_near / ts_ra
python -m src.cov_uda --dataset bci2a --strategies none ea ea_near ts_ra --save-predictions --out-dir outputs/cov_uda_B
python -m src.selector_eval prepare --dataset bci2a --families none ea ea_near ts_ra --out-dir outputs/cov_uda_B
python -m src.selector_eval evaluate --tag bci2a_exclude --families none ea ea_near ts_ra --out-dir outputs/cov_uda_B
python -m src.cov_uda --dataset openbmi --strategies none ea ea_near ts_ra --save-predictions --out-dir outputs/cov_uda_B
python -m src.selector_eval prepare --dataset openbmi --families none ea ea_near ts_ra --out-dir outputs/cov_uda_B
python -m src.selector_eval evaluate --tag openbmi_both --families none ea ea_near ts_ra --out-dir outputs/cov_uda_B

# split-half headroom from existing v2 per-trial predictions; outputs print JSON to console
python -m src.selector_eval headroom --predictions outputs/cov_uda_B/cov_uda_predictions_bci2a_exclude.npz --families none ea ea_near ts_ra
python -m src.selector_eval headroom --predictions outputs/cov_uda_B/cov_uda_predictions_openbmi_both.npz --families none ea ea_near ts_ra
```

فرمان‌ها بر اساس parserهای `src/cov_uda.py:570-604` و `src/selector_eval.py:430-501` هستند؛ مسیرهای processed/label پیش‌فرض باید در محیط جاری موجود باشند. اجرا نشده‌اند چون محاسبات اصلی طولانی‌اند. برای OpenBMI نسخهٔ `train`/`test` یا آستانهٔ amplitude متفاوت، tag و args باید متناسب تغییر کنند.

## 4. هایپرپارامترها و تنظیمات

| تنظیم | مقدار کد/خروجی | شاهد |
|---|---|---|
| CSP | ۴ فیلتر؛ generalized eigenproblem؛ مرتب‌سازی بر اساس دورترین مقدار ویژه از 0.5 | `src/cov_uda.py:53,105-109`; Stage 4 نیز `docs/stage4_csp_lda.md:23` |
| covariance | `XXᵀ / n_samples` و میانگین روی trials؛ centered نیست | `src/adaptation.py:34-49` |
| EA | inverse square root از میانگین covarianceهای target adaptation بدون label | `src/cov_uda.py:97-102`; `src/adaptation.py:52-56` |
| RA | Karcher fixed-point؛ max 100 iterations، tol 1e-9؛ shrink 0.01 ثابت در caller | `src/cov_uda.py:55,140-163,174` |
| CORAL | reg=0.1؛ افزودن `reg*trace(C)/d*I` | `src/cov_uda.py:54`; `src/adaptation.py:59-83` |
| Tangent space | shrink 0.01؛ LDA `solver='lsqr', shrinkage='auto'` | `src/cov_uda.py:303-307,339-366` |
| LDA | covariance runner ساده: sklearn default؛ tangent-space: LSQR/auto | `src/cov_uda.py:233,366` |
| `ea_near` | نزدیک‌ترین نصف source subjectها (fraction 0.5؛ ثابت) | `src/cov_uda.py:300-334` |
| selector features | `log_trace, log_cond, spec_entropy, dispersion, dist_to_sources` | `src/selector_eval.py:52-53,65-91` |
| Ridge / Boosting | Ridge alpha=10؛ GradientBoosting n_estimators=50, max_depth=2, lr=.05, subsample=.8, random_state=0 | `src/selector_eval.py:54,283-287` |
| conservative margins | 0, .01, .02, .03, .05, inf؛ انتخاب margin با LOO روی فقط training outcomes | `src/selector_eval.py:117,125-145` |
| max_train | default None؛ در صورت مقدار، زیرمجموعهٔ sourceها با seed×1000 + held-out انتخاب می‌شود | `src/selector_eval.py:159-165,189-191` |
| seeds | nested seed=0؛ confirm seed=20261207؛ confirm n=14؛ EEGNet seed=42؛ split-half seed=0 | `src/selector_eval.py:148-160,379-386`; `src/eegnet_baseline.py:39-50` |
| confirm split | تعداد ۱۴ فرد؛ انتخاب تصادفی deterministic از subject idها؛ `confirm_split` | `src/selector_eval.py:148-155`; CLI `:452-454` |
| bootstrap / آزمون | bootstrap paired 10,000 تکرار، seed=0؛ Wilcoxon و paired t-test محاسبه می‌شوند | `src/cov_uda.py:512-545`; Selector bootstrap/Wilcoxon `src/selector_eval.py:367-370` |
| EEGNet | temporal Conv(1×64)، spatial depthwise، depth multiplier؛ f1=8, depth=2, dropout=.25؛ 100 epoch max، patience=15، Adam lr=.001, batch=16, wd=.0001, input scale 1e-6؛ validation با یک source subject چرخشی در LOSO و بهترین epoch فقط از validation؛ seed 42 | `src/eegnet.py:9-56`; `src/eegnet_baseline.py:39-50,142-188,249-274` |

## 5. معیارها

- CLI covariance/UDA محاسبه می‌کند: Accuracy, Balanced Accuracy, Cohen's Kappa؛ `src/cov_uda.py:477-481`. Stage 4 و EEGNet هم همین سه معیار را محاسبه می‌کنند: `src/csp_lda_baseline.py:222-224`; `src/eegnet_baseline.py:288-290`.
- Selector nested outcomes معیار target-side آن `balanced_accuracy_score` است؛ `src/selector_eval.py:199-204`. ارزیابی گزارش Selector و oracle هم با BA است؛ `src/selector_eval.py:290-372`.
- LangGraph در node ارزیابی BA و kappa می‌دهد، ولی Accuracy را در record عامل محاسبه نمی‌کند؛ `src/agent_graph.py:232-250`.
- Dashboard فقط BA، kappa و اختلاف BA بر حسب percentage point نمایش می‌دهد؛ `app.py:201-220`.
- **محتوای D11 (متن فایل با علامت ±):** «Accuracy is the primary metric. Balanced accuracy and Cohen's kappa are secondary. Report per-subject results and mean ± sample SD (ddof=1) across 9 BCI IV-2a subjects.» (`docs/decisions.md:19`). بنابراین Selector/agent/dashboard که عمدتاً BA عرضه می‌کنند با ترتیب اولویت D11 کاملاً هم‌راستا نیستند؛ ارزیابی باید accuracy را primary نگه دارد و BA/kappa را secondary گزارش کند.

## 6. خلاصهٔ D01–D19

| ID | عنوان کوتاه | وضعیت | محتوا |
|---|---|---|---|
| D01 | سناریو | DECIDED | cross-subject UDA؛ few-shot اختیاری |
| D02 | task | DECIDED | چپ/راست؛ چهارکلاسهٔ 2a فقط ثانویه |
| D03 | دیتاست اضافه | DECIDED | OpenBMI؛ PhysioNet بررسی شد اما در ارزیابی جاری نیست |
| D04 | منبع داده | DECIDED | GDF اصلی |
| D05 | پروتکل | DECIDED | LOSO, UDA |
| D06 | adaptation/test 2a | DECIDED | target T بی‌برچسب برای adaptation؛ E برای test |
| D07 | source session | DECIDED | BCI source از T |
| D08 | epoch | DECIDED | 0.5–2.5 s بعد cue |
| D09 | filter/notch | DECIDED | FIR zero-phase 8–30 Hz؛ بدون notch اضافی |
| D10 | rejected annotation | DECIDED | همهٔ trialها با flag نگه‌داری شوند |
| D11 | معیار | DECIDED | Accuracy اصلی؛ BA و kappa ثانویه؛ mean±sample SD |
| D12 | تعریف best و featureها | OPEN | انتخاب راهبرد و featureها هنوز تصمیم‌گیری نهایی نشده |
| D13 | رد trials در مدل | DECIDED | primary exclude؛ sensitivity include |
| D14 | Stage 4 | DECIDED | CSP+LDA zero-shot؛ 4 component، reg=None، exclude |
| D15 | ارزیابی دیتاست | DECIDED | جداگانه با پروتکل هر دیتاست |
| D16 | آموزش Selector بین‌دیتاستی | OPEN | pooled یا dataset-aware باید بررسی شود |
| D17 | اختیار پژوهشگر | DECIDED | تصمیم علمی متعلق به پژوهشگر است |
| D18 | بهبود Selector | OPEN | گزینه‌های پژوهشی، هنوز تصویب/انتخاب نشده‌اند |
| D19 | پروتکل OpenBMI | DECIDED | Session 1 source/adaptation؛ Session 2 test |

منبع همهٔ سطرها: `docs/decisions.md:9-27`. ارجاع‌های نادرست تصمیم در commentها در `src/cov_uda.py:274-304` هستند و در بخش 13 فهرست شده‌اند. فایل `agent_briefing.md:150` می‌گوید پروتکل OpenBMI باید با کد و تصمیم authoritative تطبیق داده شود؛ کد حاضر با D19 منطبق است.

## 7. EEGNet baseline

پروتکل واقعی: cross-subject/cross-session zero-shot؛ sourceها Session T، target Session E؛ source validation subject به‌صورت چرخشی از sourceها جدا می‌شود تا epoch منتخب از validation loss تعیین شود، سپس مدل با همهٔ source subjects و epoch شمار انتخاب‌شده دوباره fit می‌شود. target T خوانده نمی‌شود. شاهد: `src/eegnet_baseline.py:1-8,216-274`.

BCI IV-2a، خروجی `outputs/stage5_eegnet_full/summary_eegnet.json` (۹ نفر، GPU `cuda`):

| روش | Accuracy mean±SD | Balanced Accuracy mean±SD | Kappa mean±SD |
|---|---:|---:|---:|
| EEGNet | 0.5734 ± 0.1379 | 0.5699 ± 0.1392 | 0.1400 ± 0.2786 |
| CSP+LDA | 0.6623 ± 0.1480 | 0.6621 ± 0.1478 | 0.3243 ± 0.2956 |

فایل per-subject EEGNet در `outputs/stage5_eegnet_full/fold_results_eegnet.csv`; CSP+LDA در `outputs/stage4_csp_lda/fold_results_rejected-exclude_reg-none.csv`. کپی‌ها: [eegnet_bci2a_per_subject.csv](eegnet_bci2a_per_subject.csv), [csp_lda_bci2a_per_subject.csv](csp_lda_bci2a_per_subject.csv). **OpenBMI EEGNet: NOT FOUND**. `stage5_eegnet/` خروجی ناقص‌تری دارد؛ summary بالا از `_full` انتخاب شد چون ۹ نفر کامل ثبت شده‌اند.

## 8. LangGraph

`AgentState` فیلدها: `dataset, subject, status, validation, features, selection, prediction, metrics, decision_log`؛ `prediction` خلاصهٔ شمارش/هش است و خود label/prediction array در state serializable نگه‌داری نمی‌شود. شاهد `src/agent_graph.py:56-65,220-225`.

Nodeها: `validate_input`, `extract_features`, `select_strategy`, `execute_{family}` برای هر family انتخاب‌شده، `evaluate`, `report`. یال‌ها: START→validate؛ conditional valid→extract و invalid→report؛ extract→select؛ conditional select→execute strategy؛ هر execute→evaluate→report→END. شاهد `src/agent_graph.py:256-275`.

Modeها: policy ثابت (اجرای راهبرد ثابت) و conservative (EA پیش‌فرض، تغییر فقط اگر پیش‌بینی به margin برسد)؛ `src/agent_graph.py:74-80,360-398` و UI `app.py:120-145`. target label provider lazy است؛ در score mode فقط به evaluate node سپرده می‌شود؛ `src/agent_graph.py:146-151,232-250,348-357,437-459`. فیلدهای record قابل serialise و نوشتن JSON را در `src/agent_graph.py:283-288` دنبال کنید؛ مسیر پیش‌فرض `outputs/agent/agent_record_...json` و نمونهٔ واقعی `outputs/agent/agent_record_openbmi_S07.json` است. نمونهٔ موجود JSON فیلدهای `decision_log, features, metrics, prediction, selection, status, subject, validation` دارد؛ کل state در JSON ذخیره می‌شود (`src/agent_graph.py:283-288`).

## 9. Dashboard

کنترل‌های UI: dataset، subject، mode انتخاب strategy، در mode ثابت family strategy، toggle ارزیابی با target labels، دکمهٔ اجرای comparison؛ مسیر فایل‌های `outcomes` و `descriptors` در کد تعیین می‌شود. شاهد کلی `app.py:100-169` و لیست انتخاب خانواده `app.py:16,50-58`.

نمایش: وضعیت اجرای Selector و fixed EA؛ راهبرد انتخاب‌شده و fixed baseline؛ خلاصه/جزئیات انتخاب؛ Selected و Fixed Balanced Accuracy و Cohen’s Kappa؛ اختلاف BA برحسب percentage points؛ جدول همان معیارها؛ دو decision log. هرکدام در `app.py:183-229`. Kappa به‌عنوان معیار توافق تعدیل‌شده با توافق تصادفی استفاده می‌شود، اما توضیح معنای فرمولی در خود UI **NOT FOUND** (`app.py:207-220`). وقتی score خاموش باشد target labels بارگذاری نمی‌شود و metrics نمایش داده نمی‌شوند (`app.py:198-200`).

## 10. قطعه‌کدهای قابل درج و پیوست

هشت snippet کوتاه در `report_assets/snippets/` قرار دارد: covariance، EA whitening، RA mean، CSP، CORAL، nested outcome loop/leakage guard، conservative pick و ساخت graph. هر قطعه فقط از بازه‌های زیر برداشته شده:

| Snippet | فایل/خط |
|---|---|
| covariance | `src/adaptation.py:35-49` |
| EA whitening | `src/adaptation.py:52-56` |
| RA mean | `src/cov_uda.py:140-163` |
| CSP filters | `src/cov_uda.py:105-109` |
| CORAL | `src/adaptation.py:59-83` |
| nested outcome/leakage prevention | `src/selector_eval.py:183-206` |
| conservative_pick | `src/selector_eval.py:125-145` |
| LangGraph graph | `src/agent_graph.py:252-275` |

پیوست‌های پیشنهادی بر اساس شواهد: `src/adaptation.py`, `src/cov_uda.py`, `src/selector_eval.py`, `src/agent_graph.py`, `src/preprocessing.py`, `src/openbmi_preprocessing.py`, `src/eegnet.py`, `src/eegnet_baseline.py`, و دو config پیش‌پردازش. فایل‌های کامل را بنا به نیاز پیوست کنید؛ کل repository به‌عنوان متن پایان‌نامه مناسب نیست.

## 11. CSVهای داده برای رسم

- per-subject strategy metrics (نسخه v2، شامل همهٔ راهبردهای strategy run): [bci2a_strategy_scores_v2.csv](bci2a_strategy_scores_v2.csv), [openbmi_strategy_scores_v2.csv](openbmi_strategy_scores_v2.csv). فایل per-subject selector prediction/score در خروجی‌های موجود **NOT FOUND**؛ summaryها فقط aggregate و selection count دارند. CSVهای outcomes برای بازآموزی/تحلیل nested در دسترس‌اند، اما خودشان final selector prediction نیستند.
- nested outcome rows: [bci2a_nested_outcomes_v2.csv](bci2a_nested_outcomes_v2.csv), [openbmi_nested_outcomes_v2.csv](openbmi_nested_outcomes_v2.csv). این‌ها شامل ستون‌های `held_out, subject, strategy, ba` هستند؛ برای هر held-out، outcomeهای train subjectها هم حاضرند، پس برای رسم نهایی فقط `held_out == subject` را فیلتر کنید.
- descriptors: [bci2a_descriptors_v2.csv](bci2a_descriptors_v2.csv), [openbmi_descriptors_v2.csv](openbmi_descriptors_v2.csv). NPZهای اصلی چهار feature خام و `log_ref` را ذخیره می‌کنند (`src/selector_eval.py:463-467`). ستون پنجم `dist_to_sources_all_other_subjects` از همان `log_ref`ها و میانگین log-reference همهٔ subjectهای دیگر محاسبه شده است. این یک descriptor فی subject برای رسم است؛ در nested training، source set بسته به held-out و subject متفاوت است و فاصله باید با همان source subset محاسبه شود.

## 12. محیط و فرمان‌ها

نسخه‌های مشاهده‌شده در محیط `eeg-project`: Python 3.11.17، Windows 10 build 26300، numpy 2.4.6، scipy 1.17.1، scikit-learn 1.9.1، MNE 1.13.2، torch 2.6.0+cu124، langgraph 1.2.17، streamlit 1.68.0، pytest 9.2.0. `torch.cuda.is_available()`=True؛ خروجی EEGNet summary مقدار `device: cuda` را ثبت می‌کند؛ پس GPU در baseline EEGNet استفاده شده. این‌ها وضعیت فعلی محیط‌اند، نه الزاماً وضعیت زمان تولید هر output. `requirements.txt:1-15` نسخه‌های عمده را pin می‌کند اما streamlit/pytest را نه.

فرمان‌های مستند/قابل استخراج برای baselineها: `python -m src.preprocessing` و `python -m src.openbmi_preprocessing` در docstring همان فایل‌ها؛ CSP+LDA: `python -m src.csp_lda_baseline`; EEGNet: `python -m src.eegnet_baseline`; UDA: `python -m src.cov_uda`; Selector: `python -m src.selector_eval` با subcommandهای `nested`, `evaluate`, `headroom` در parser `src/selector_eval.py:438-501`. README فرمان بازتولید یکپارچهٔ نتایج را ثبت نکرده؛ **NOT FOUND**. برای اجرای دقیق ابتدا `python -m src.cov_uda --help` و `python -m src.selector_eval --help` اجرا شود و input dirs متناسب تنظیم گردد. هیچ job بازتولید طولانی در این کار اجرا نشده است.

## 13. ناسازگاری‌ها و چیزهای نامعلوم

- Commentهای `src/cov_uda.py:274-304` به decision number اشتباه اشاره می‌کنند: ensemble comment به D16 اشاره کرده، درحالی‌که D16 تصمیم Cross-dataset Selector است؛ comment strategy-family به D17 اشاره کرده، درحالی‌که D17 اختیار پژوهشگر را ثبت می‌کند.

- D11 Accuracy را primary می‌داند، اما Selector، LangGraph evaluation و dashboard روی Balanced Accuracy تمرکز دارند؛ شواهد بخش 5.
- README فهرست ابزارها را شامل `pyriemann` می‌داند (`README.md:25-30`). نسخهٔ نصب‌شده 0.12 است، اما `requirements.txt:4-15` آن را فهرست نمی‌کند و در sourceهای مسیر فعلی فراخوانی آن پیدا نشد؛ RA با fixed-point محلی در `src/cov_uda.py:140-163` نوشته شده است.
- نتایج مختلف نسخه‌ای‌اند: برای BCI v1 Ridge=0.6877 و v2 Ridge=0.7105؛ OpenBMI headroom هم از 0.0035 در v1 به 0.0375 در v2 می‌رسد. نام‌گذاری/metadata مشخص می‌کند familyها متفاوت‌اند؛ عددها را بدون نسخه‌گذاری با هم ادغام نکنید.
- `outputs/headroom/` محتوای خلاصهٔ اجرای covariance با `tag=openbmi_both` دارد و ستون `split_half_oracle` ندارد؛ عنوان پوشه به‌تنهایی اثبات وجود خروجی split-half نیست.
- BCI accuracy/Balanced Accuracy در این binary run بسیار نزدیک‌اند ولی primary metric مستند همچنان Accuracy است؛ در جدول‌های Selector، BA معیار outcome است.
- PhysioNet به‌عنوان بررسی‌شده/حذف‌شده در D03 آمده، اما دلیل حذف یگانه ثبت نشده. README و briefing نیز می‌گویند compatibility کامل ثابت نشده (`agent_briefing.md:161-171`).
- کد/data manifestها در این کار برای بازشماری خام trial/channel و بررسی برچسب فایل‌های خام خوانده نشدند؛ تعداد واقعی پس از rejection و نام کامل فهرست کانال OpenBMI در این fact sheet **NOT FOUND**.
- فرمان تاریخی دقیق تولید تک‌تک خروجی‌ها (commit/tag اجرا، args کامل، نسخه‌های همان روز) از CSVها و بسیاری از JSONها قابل اثبات نیست؛ برایشان `NOT FOUND` ثبت شده است.

### چیزهایی که نتوانستم راستی‌آزمایی کنم

- عدد split-half headroom واقعی برای هر دو دیتاست یا هر دو family version.
- Conservative result BCI IV-2a و full-54 OpenBMI در همان summary اصلی نسخه v2؛ فقط نتیجهٔ OpenBMI development-40 ذخیره شده است.
- یک CSV تجمیعی از هر پنج Selector feature برای هر held-out nested run؛ `dist_to_sources` وابسته به source-set است.
- EEGNet OpenBMI یا آزمون عملکردی که از مانع MNE settings عبور کند.
- فرمان تاریخی/commit دقیقی که هر فایل output را ساخته، و جزئیات کامل منبع/مراجع کانال در همهٔ data files.
- خروجی per-subject نهایی برای انتخاب‌های Ridge/Boosting/conservative؛ summary aggregate در دسترس است ولی CSV نهایی انتخاب‌ها ثبت نشده.
