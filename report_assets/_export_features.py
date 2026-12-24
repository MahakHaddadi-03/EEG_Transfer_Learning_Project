from pathlib import Path
import numpy as np,csv
for src,dst in [('outputs/cov_uda_B/selector_descriptors_bci2a_exclude.npz','report_assets/bci2a_descriptors_v2.csv'),('outputs/cov_uda_B/selector_descriptors_openbmi_both.npz','report_assets/openbmi_descriptors_v2.csv')]:
 d=np.load(src); subjects=d['subjects']; feats=d['feats']; logs=d['log_ref']; rows=[]
 for i,sid in enumerate(subjects):
  refs=np.delete(logs,i,axis=0); dist=float(np.linalg.norm(logs[i]-refs.mean(axis=0)))
  rows.append([int(sid),*map(float,feats[i]),dist])
 with open(dst,'w',newline='',encoding='utf-8') as f:
  w=csv.writer(f); w.writerow(['subject','log_trace','log_cond','spec_entropy','dispersion','dist_to_sources_all_other_subjects']); w.writerows(rows)
p=Path('report_assets/report_facts.md'); s=p.read_text(encoding='utf-8')
s=s.replace('summary ghi داده `device: cuda` است;', 'summary مقدار `device: cuda` را ثبت می‌کند;')
s=s.replace('NPZهای اصلی فقط چهار feature خام و `log_ref` ذخیره می‌کنند؛ `dist_to_sources` به مجموعهٔ sourceها بستگی دارد. بنابراین CSVهای descriptor تنها چهار مقدار خام subject-only را دربر می‌گیرند و `dist_to_sources` عمداً حذف شده، چون برای held-outهای مختلف متفاوت است. برای همهٔ پنج feature دقیق، descriptor باید برای هر سطر nested و source-set همان held-out دوباره محاسبه شود؛ خروجی‌های موجود چنین CSV کامل/مستقیمی ندارند.', 'NPZهای اصلی چهار feature خام و `log_ref` ذخیره می‌کنند (`src/selector_eval.py:463-467`). CSVهای descriptor شامل چهار مقدار ذخیره‌شده و feature پنجم `dist_to_sources` هستند که از `log_ref` همین NPZها، با میانگین log-reference همهٔ subjectهای دیگر، محاسبه شده است. این تعریف per-subject برای تصویرسازی است؛ در nested training، source-set بسته به held-out و subject متفاوت است و فاصله باید با همان source subset محاسبه شود.')
s=s.replace('**NOT FOUND**؛ استفاده از آن در مسیر جاری **NOT FOUND**.', '**NOT CHECKED**؛ در فایل‌های مسیر جاریِ بررسی‌شده، فراخوانی آن پیدا نشد.')
p.write_text(s,encoding='utf-8')
