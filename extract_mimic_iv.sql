-- 1. 定义研究人群与 4 小时时间窗口
WITH cohort AS (
  SELECT 
    ie.subject_id, 
    ie.hadm_id, 
    ie.stay_id,
    ie.intime AS icu_intime,
    ie.intime + INTERVAL '4 hours' AS time_boundary,
    p.gender, 
    p.anchor_age AS age,
    ad.hospital_expire_flag AS label
  FROM mimiciv_icu.icustays ie
  JOIN mimiciv_hosp.patients p ON ie.subject_id = p.subject_id
  JOIN mimiciv_hosp.admissions ad ON ie.hadm_id = ad.hadm_id
  WHERE p.anchor_age > 18
),

-- 2. 生命体征及呼吸机参数 (约 20 个特征)
vitals AS (
  SELECT 
    c.stay_id,
    AVG(CASE WHEN itemid = 220045 THEN valuenum END) AS hr,
    AVG(CASE WHEN itemid IN (220179, 220050) THEN valuenum END) AS sbp,
    AVG(CASE WHEN itemid IN (220180, 220051) THEN valuenum END) AS dbp,
    AVG(CASE WHEN itemid IN (220181, 220052) THEN valuenum END) AS map,
    AVG(CASE WHEN itemid = 220210 THEN valuenum END) AS resp_rate,
    AVG(CASE WHEN itemid = 220277 THEN valuenum END) AS spo2,
    AVG(CASE WHEN itemid IN (223762, 223761) THEN 
             (CASE WHEN itemid = 223761 THEN (valuenum - 32) * 5/9 ELSE valuenum END) 
        END) AS temp,
    MIN(CASE WHEN itemid = 220739 THEN valuenum END) AS gcs_eye,
    MIN(CASE WHEN itemid = 223900 THEN valuenum END) AS gcs_verbal,
    MIN(CASE WHEN itemid = 223901 THEN valuenum END) AS gcs_motor,
    AVG(CASE WHEN itemid = 223835 THEN valuenum END) AS fio2,
    AVG(CASE WHEN itemid = 220339 THEN valuenum END) AS peep,
    STDDEV(CASE WHEN itemid = 220045 THEN valuenum END) AS hr_std,
    STDDEV(CASE WHEN itemid IN (220181, 220052) THEN valuenum END) AS map_std
  FROM mimiciv_icu.chartevents c
  JOIN cohort ON c.stay_id = cohort.stay_id
  WHERE c.charttime BETWEEN cohort.icu_intime AND cohort.time_boundary
  GROUP BY c.stay_id
),

-- 3. 实验室化验指标 (约 30 个特征)
labs AS (
  SELECT 
    co.stay_id,
    MAX(CASE WHEN itemid IN (50912, 52541) THEN valuenum END) AS creatinine,
    AVG(CASE WHEN itemid = 50971 THEN valuenum END) AS potassium,
    AVG(CASE WHEN itemid = 50983 THEN valuenum END) AS sodium,
    AVG(CASE WHEN itemid = 50882 THEN valuenum END) AS bicarbonate,
    AVG(CASE WHEN itemid = 50902 THEN valuenum END) AS chloride,
    MAX(CASE WHEN itemid = 50910 THEN valuenum END) AS bun,
    MAX(CASE WHEN itemid = 50931 THEN valuenum END) AS glucose,
    MAX(CASE WHEN itemid = 50813 THEN valuenum END) AS lactate,
    MIN(CASE WHEN itemid = 50820 THEN valuenum END) AS ph,
    AVG(CASE WHEN itemid = 50802 THEN valuenum END) AS base_excess,
    AVG(CASE WHEN itemid = 50821 THEN valuenum END) AS po2,
    AVG(CASE WHEN itemid = 50818 THEN valuenum END) AS pco2,
    MAX(CASE WHEN itemid = 51301 THEN valuenum END) AS wbc,
    MIN(CASE WHEN itemid = 51222 THEN valuenum END) AS hemoglobin,
    AVG(CASE WHEN itemid = 51221 THEN valuenum END) AS hematocrit,
    MIN(CASE WHEN itemid = 51265 THEN valuenum END) AS platelets,
    AVG(CASE WHEN itemid = 51279 THEN valuenum END) AS rdw,
    MAX(CASE WHEN itemid = 51237 THEN valuenum END) AS inr,
    MAX(CASE WHEN itemid = 51274 THEN valuenum END) AS pt,
    MAX(CASE WHEN itemid = 51275 THEN valuenum END) AS ptt,
    MAX(CASE WHEN itemid = 50861 THEN valuenum END) AS ast,
    MAX(CASE WHEN itemid = 50878 THEN valuenum END) AS alt,
    MAX(CASE WHEN itemid = 50863 THEN valuenum END) AS alp,
    MAX(CASE WHEN itemid = 50960 THEN valuenum END) AS magnesium
  FROM mimiciv_hosp.labevents l
  JOIN cohort co ON l.hadm_id = co.hadm_id
  WHERE l.charttime BETWEEN co.icu_intime AND co.time_boundary
  GROUP BY co.stay_id
),

-- 4. 尿量汇总
outputs AS (
  SELECT 
    co.stay_id,
    SUM(value) AS urine_output
  FROM mimiciv_icu.outputevents o
  JOIN cohort co ON o.stay_id = co.stay_id
  WHERE o.charttime BETWEEN co.icu_intime AND co.time_boundary
    AND itemid IN (226559, 226560, 226561, 226584, 227488, 227489)
  GROUP BY co.stay_id
)

-- 5. 最终连接并输出结果
SELECT 
  c.*, 
  v.hr, v.sbp, v.dbp, v.map, v.resp_rate, v.spo2, v.temp, 
  v.gcs_eye, v.gcs_verbal, v.gcs_motor, v.fio2, v.peep, v.hr_std, v.map_std,
  l.creatinine, l.potassium, l.sodium, l.bicarbonate, l.chloride, l.bun, l.glucose,
  l.lactate, l.ph, l.base_excess, l.po2, l.pco2, l.wbc, l.hemoglobin, l.hematocrit,
  l.platelets, l.rdw, l.inr, l.pt, l.ptt, l.ast, l.alt, l.alp, l.magnesium,
  o.urine_output
FROM cohort c
LEFT JOIN vitals v ON c.stay_id = v.stay_id
LEFT JOIN labs l ON c.stay_id = l.stay_id
LEFT JOIN outputs o ON c.stay_id = o.stay_id
ORDER BY c.stay_id;
