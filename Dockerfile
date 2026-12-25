FROM public.ecr.aws/lambda/python:3.12

ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

COPY requirements.txt ${LAMBDA_TASK_ROOT}/requirements.txt
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY lambda_src ${LAMBDA_TASK_ROOT}/lambda_src
COPY data/xg_model.csv ${LAMBDA_TASK_ROOT}/data/xg_model.csv

CMD ["lambda_src.handler.lambda_handler"]
