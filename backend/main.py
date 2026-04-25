# ============================================
# main.py - 메인 실행 파일
# ============================================

import os
import config
from data_loader import DataLoader
from model import ESC50Model
from trainer import Trainer
from utils import plot_training_history, save_model, save_label_classes, set_seeds
from predictor import Predictor


def main():
    """메인 실행 함수"""

    print("=" * 50)
    print("ESC-50 환경 소리 분류 프로젝트")
    print("=" * 50)

    # 0. 재현성을 위한 시드 고정
    set_seeds()

    # 1. 데이터 로드
    print("\n[1단계] 데이터 로드 및 전처리")
    data_loader = DataLoader()
    data_loader.load_metadata()

    X_train, X_test, y_train, y_test = data_loader.prepare_data()

    # 2. 모델 생성
    print("\n[2단계] 모델 생성")
    num_classes = len(data_loader.label_encoder.classes_)
    input_shape = X_train.shape[1:]

    esc_model = ESC50Model()
    model = esc_model.build(input_shape, num_classes)
    esc_model.compile()

    print("\n모델 구조:")
    esc_model.summary()

    # 3. 모델 학습
    print("\n[3단계] 모델 학습")
    trainer = Trainer(model)
    history = trainer.train(X_train, y_train, X_test, y_test)

    # 4. 모델 평가
    print("\n[4단계] 모델 평가")
    trainer.evaluate(X_test, y_test)

    # 5. 결과 시각화 및 저장
    print("\n[5단계] 결과 저장")
    plot_training_history(history)
    save_model(model)
    save_label_classes(data_loader.label_encoder)

    # 6. 예측 예시
    print("\n[6단계] 예측 준비 완료")
    predictor = Predictor(model, data_loader.label_encoder)

    print("\n학습이 완료되었습니다!")
    print(f"모델 저장 위치: {config.MODEL_SAVE_PATH}/{config.MODEL_NAME}")

    # 예측 예시 (옵션)
    # example_file = "path/to/audio/file.wav"
    # pred_class, confidence = predictor.predict(example_file)
    # print(f"예측 클래스: {pred_class}, 확신도: {confidence:.2%}")


if __name__ == "__main__":
    main()