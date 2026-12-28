"""Create compact, non-identifying CSV companions to the archive audit."""
from check_results import *
import csv
with (base/'split_check.csv').open('w',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['scope','configuration','type_of_key','support_cases','query_cases','common_cases','support_keys','query_keys','common_keys','query_target_pairs'])
    for ds,z in D['splits'].items():
        writer.writerow(['delineation_5shot',ds,'+'.join(z['key_sources']),*z['cases'],*z['keys'],z['n']])
    for k,z in D['glas_classification'].items():
        writer.writerow(['classification_'+k+'shot_per_class','glas','warwick_grade_csv_patient_id',*z['cases'],*z['keys'],z['n']])
with (base/'scores_by_shot.csv').open('w',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['system','shots','Mod10_pct','CI_low','CI_high','Tgt43_pct','Orig9_pct','Pathology_pct','invalid_n','invalid_given_credit_n','legacy_Mod10_pct','no_FDG_Mod10_pct','nonempty_GT_Mod10_pct','ASSD_modality_mm','nonempty_pairs_n','ASSD_nonempty_mm','extent_mm'])
    for name,m in ids.items():
        for k,z in A[m].items():
            n,v,_=z['distances']['both_nonempty']
            writer.writerow([name,k,z['mod10'],*z['ci'],z['tgt43'],z['orig9'],z['m']['Pathology'],z['n_invalid'],z['changes'],z['legacy'],z['no_fdg'],z['positive'],z['assd_mod'],n,v,G['models'][m].get(k,{}).get('axis_specific','')])
