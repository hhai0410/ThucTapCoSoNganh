"""Create separate Figures 2.8/2.9 from recorded experiment data, no DOCX edits."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Report/bo_sung_final/hinh'

def n(v,d=4): return f'{v:.{d}f}'.replace('.',',')
def pct(v): return n(v*100,2)+'%'
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    r=json.loads((ROOT/'outputs/final/validation_metrics.json').read_text(encoding='utf-8'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    baseline=next(v for v in r['results'] if v['model']=='Logistic Regression')
    m=baseline['holdout'];tn,fp=m['confusion_matrix'][0];fn,tp=m['confusion_matrix'][1]
    fig=plt.figure(figsize=(9,4.8));ax=fig.add_axes([.03,.02,.94,.96]);ax.axis('off')
    ax.text(.5,.95,'KẾT QUẢ MÔ HÌNH BASELINE',ha='center',weight='bold',fontsize=16,color='#123044')
    ax.text(.5,.87,'Logistic Regression · Không SMOTE · C = 1 · class_weight = None',ha='center',fontsize=11)
    rows=[['Ngưỡng từ OOF train',n(m['threshold'],8),'ROC-AUC',n(m['roc_auc'])],
          ['Recall',pct(m['recall']),'Precision',pct(m['precision'])],
          ['F1-Score',n(m['f1']),'F2-Score',n(m['f2'])],
          ['TP / FN',f'{tp} / {fn}','FP / TN',f'{fp} / {tn}'],
          ['Specificity',pct(tn/(tn+fp)),'Average Precision',n(m['pr_auc'])]]
    tab=ax.table(cellText=rows,colWidths=[.29,.18,.30,.18],cellLoc='left',bbox=[.02,.23,.96,.54])
    tab.auto_set_font_size(False);tab.set_fontsize(11)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('#d6e1e7');cell.set_facecolor('#edf5f7' if i%2==0 else 'white')
        if j%2==1:cell.get_text().set_weight('bold')
    ax.text(.5,.13,'Tập kiểm tra phát triển: 1.022 mẫu, 50 mẫu dương tính.',ha='center',fontsize=10)
    ax.text(.5,.06,'Tổng hợp từ validation_metrics.json; không phải ảnh chụp log chạy mới.',ha='center',fontsize=9,color='#607582')
    save(fig,'hinh_2_8_ket_qua_baseline')

    fig=plt.figure(figsize=(10,5.5));ax=fig.add_axes([.03,.02,.94,.96]);ax.axis('off')
    ax.text(.5,.96,'SO SÁNH VÀ LỰA CHỌN MÔ HÌNH TRIỂN KHAI',ha='center',weight='bold',fontsize=15,color='#123044')
    ax.text(.5,.89,'OOF train: chọn ngưỡng tối đa F2 với Recall ≥97,5%; chọn mô hình theo Precision OOF.',ha='center',fontsize=10)
    rows=[]
    for e in r['results']:
        cv=e['cv'];h=e['holdout']
        rows.append([e['model'],pct(cv['recall']),pct(cv['precision']),n(h['threshold'],6),pct(h['recall']),n(h['roc_auc'])])
    tab=ax.table(cellText=rows,colLabels=['Mô hình','Recall\nOOF train','Precision\nOOF train','Ngưỡng','Recall\nkiểm tra','ROC-AUC\nkiểm tra'],
                 colWidths=[.24,.15,.16,.15,.15,.15],cellLoc='center',bbox=[0,.43,1,.36])
    tab.auto_set_font_size(False);tab.set_fontsize(10.5)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('#d6e1e7')
        if i==0:cell.set_facecolor('#123044');cell.get_text().set_color('white');cell.get_text().set_weight('bold')
        elif rows[i-1][0]==r['selected']:cell.set_facecolor('#e2f2ee');cell.get_text().set_weight('bold')
        else:cell.set_facecolor('#f8fafb' if i%2 else 'white')
    chosen=next(v for v in r['results'] if v['model']==r['selected']);h=chosen['holdout']
    ax.text(.02,.34,'Mô hình được chọn: '+r['selected'],weight='bold',fontsize=13,color='#087f8c')
    ax.text(.02,.27,f"Ngưỡng {n(h['threshold'],8)} · Recall {pct(h['recall'])} · Precision {pct(h['precision'])} · AUC {n(h['roc_auc'])}",fontsize=11)
    ax.text(.02,.20,'File triển khai: outputs/models/model_pipeline.pkl',fontsize=11)
    ax.text(.02,.12,'Quy tắc chọn cuối áp dụng trong RF / XGBoost / LightGBM; Logistic Regression là baseline.',fontsize=9,color='#607582')
    ax.text(.02,.055,'Nguồn: kết quả thực nghiệm đã lưu. Tập kiểm tra phát triển đã được quan sát qua nhiều vòng.',fontsize=9,color='#607582')
    save(fig,'hinh_2_9_so_sanh_chon_mo_hinh')
    print('Created Figures 2.8 and 2.9 in',OUT)

if __name__=='__main__':main()
