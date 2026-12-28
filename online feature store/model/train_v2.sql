-- Train and register SHOPPER_REC_MODEL inside Snowflake (no local Python login needed).
-- Upload the code first, then run:  CALL ML_DEMO.STREAMING_FEATURE_STORE.TRAIN_SHOPPER_REC();
--   PUT file://<project>/model/train_v2.py @ML_DEMO.STREAMING_FEATURE_STORE.SHOP_CODE AUTO_COMPRESS=FALSE OVERWRITE=TRUE;
--   PUT file://<project>/model/ranker_features.py @ML_DEMO.STREAMING_FEATURE_STORE.SHOP_CODE AUTO_COMPRESS=FALSE OVERWRITE=TRUE;
--   PUT file://<project>/feature_store/transforms_v2.py @ML_DEMO.STREAMING_FEATURE_STORE.SHOP_CODE AUTO_COMPRESS=FALSE OVERWRITE=TRUE;
CREATE OR REPLACE PROCEDURE ML_DEMO.STREAMING_FEATURE_STORE.TRAIN_SHOPPER_REC()
  RETURNS STRING
  LANGUAGE PYTHON
  RUNTIME_VERSION = '3.11'
  PACKAGES = ('snowflake-snowpark-python', 'snowflake-ml-python==2.11.0', 'lightgbm', 'pandas', 'numpy')
  IMPORTS = ('@ML_DEMO.STREAMING_FEATURE_STORE.SHOP_CODE/train_v2.py',
             '@ML_DEMO.STREAMING_FEATURE_STORE.SHOP_CODE/ranker_features.py',
             '@ML_DEMO.STREAMING_FEATURE_STORE.SHOP_CODE/transforms_v2.py')
  HANDLER = 'train_v2.main'
  EXECUTE AS CALLER;
