# ESC-50 Classifier UML 다이어그램

본 문서는 ESC-50 Classifier 프로젝트의 구조와 동작을 UML 다이어그램(Mermaid 표기법)으로 정리한다.

---

## 1. 클래스 다이어그램 — 백엔드 코어

학습 파이프라인의 핵심 클래스와 의존 관계.

```mermaid
classDiagram
    class DataLoader {
        -str data_path
        -str audio_path
        -str meta_path
        -DataFrame metadata
        -LabelEncoder label_encoder
        +load_metadata()
        +extract_features(file_path) ndarray
        +prepare_data(test_fold) tuple
        -_normalize(mel_spec_db) ndarray
        -_extract_all() tuple
        -_load_or_build_features() tuple
        -_cache_key() str
    }

    class SpecAugment {
        <<keras.layers.Layer>>
        -int freq_mask_param
        -int time_mask_param
        -int num_freq_masks
        -int num_time_masks
        +call(inputs, training) Tensor
        -_apply_mask(x, axis, mask_param, num_masks) Tensor
        +get_config() dict
    }

    class ESC50Model {
        -keras.Model model
        +build(input_shape, num_classes) keras.Model
        +compile(learning_rate)
        +summary()
        +get_model() keras.Model
    }

    class Trainer {
        -keras.Model model
        -History history
        +train(X_train, y_train, X_val, y_val, epochs, batch_size) History
        +evaluate(X_test, y_test) tuple
        +get_callbacks() list
    }

    class Predictor {
        -keras.Model model
        -LabelEncoder label_encoder
        -DataLoader data_loader
        +predict(audio_file_path) tuple
        +predict_batch(audio_file_paths) list
    }

    class Utils {
        <<module>>
        +set_seeds(seed)
        +plot_training_history(history, save_path)
        +save_model(model, filename)
        +load_model(filename) keras.Model
        +load_label_classes(filename) ndarray
        +save_label_classes(label_encoder, filename)
    }

    ESC50Model *-- SpecAugment : 첫 레이어로 포함
    Trainer o-- ESC50Model : 학습 대상
    Predictor o-- DataLoader : 특징 추출 재사용
    Predictor ..> Utils : load_model
    Trainer ..> Utils : save_model
```

---

## 2. 클래스 다이어그램 — API 레이어

추론 서비스(FastAPI)의 클래스 구조.

```mermaid
classDiagram
    class InferenceEngine {
        <<singleton>>
        -keras.Model model
        -ndarray classes
        -str device
        +load()
        +predict(audio_path) dict
        -_warmup()
        -_extract(audio_path)$ tuple
    }

    class APISettings {
        <<BaseSettings>>
        +str host
        +int port
        +str model_filename
        +str label_filename
        +bool force_cpu
        +bool warmup_on_startup
        +int max_upload_bytes
        +tuple allowed_audio_mimes
        +int top_k
        +model_path() Path
        +label_path() Path
    }

    class HealthResponse {
        <<BaseModel>>
        +str status
        +bool model_loaded
        +int classes_count
        +str device
    }

    class ClassesResponse {
        <<BaseModel>>
        +list classes
        +int count
    }

    class Prediction {
        <<BaseModel>>
        +str label
        +float confidence
    }

    class PredictResponse {
        <<BaseModel>>
        +list~Prediction~ top_k
        +float inference_ms
        +float audio_seconds
        +bool truncated
    }

    class ErrorBody {
        <<BaseModel>>
        +str code
        +str message
    }

    class ErrorResponse {
        <<BaseModel>>
        +ErrorBody error
    }

    class Routes {
        <<APIRouter>>
        +health() HealthResponse
        +classes() ClassesResponse
        +predict(file) PredictResponse
    }

    class Server {
        <<FastAPI>>
        +lifespan(app)
        +http_exception_handler()
        +unhandled_exception_handler()
    }

    PredictResponse o-- Prediction
    ErrorResponse *-- ErrorBody
    Routes ..> InferenceEngine : 호출
    Routes ..> PredictResponse : 반환
    Routes ..> HealthResponse : 반환
    Routes ..> ClassesResponse : 반환
    Server *-- Routes : include_router
    Server ..> InferenceEngine : lifespan에서 load
    InferenceEngine ..> APISettings : 설정 참조
```

---

## 3. 클래스 다이어그램 — 프론트엔드

Vue 3 컴포넌트 및 API 클라이언트의 구조.

```mermaid
classDiagram
    class App {
        <<Component>>
        -HealthResponse health
        -File file
        -string audioUrl
        -PredictResponse result
        -boolean loading
        -string error
        +onMounted()
        +onSelect(file)
        +onPredict()
    }

    class FileUpload {
        <<Component>>
        -boolean dragOver
        -HTMLInputElement inputRef
        +onChange(event)
        +onDrop(event)
        emit select(File)
    }

    class PredictionResult {
        <<Component>>
        +PredictResponse result
    }

    class ApiClient {
        <<module>>
        +getHealth() Promise~HealthResponse~
        +getClasses() Promise~ClassesResponse~
        +predict(file) Promise~PredictResponse~
        -parse(res) Promise
    }

    class ApiException {
        <<Error>>
        +ApiError error
        +number status
    }

    class Prediction_FE {
        <<interface>>
        +string label
        +number confidence
    }

    class PredictResponse_FE {
        <<interface>>
        +Prediction[] top_k
        +number inference_ms
        +number audio_seconds
        +boolean truncated
    }

    class HealthResponse_FE {
        <<interface>>
        +string status
        +boolean model_loaded
        +number classes_count
        +string device
    }

    App *-- FileUpload : 자식 컴포넌트
    App *-- PredictionResult : 자식 컴포넌트
    App ..> ApiClient : 호출
    ApiClient ..> ApiException : throw
    PredictResponse_FE o-- Prediction_FE
    ApiClient ..> PredictResponse_FE
    ApiClient ..> HealthResponse_FE
```

---

## 4. 시퀀스 다이어그램 — 학습 파이프라인

`backend/main.py` 실행 흐름.

```mermaid
sequenceDiagram
    actor User
    participant Main as main.py
    participant Utils as utils
    participant DL as DataLoader
    participant MD as ESC50Model
    participant TR as Trainer
    participant FS as FileSystem

    User->>Main: python main.py
    Main->>Utils: set_seeds()
    Main->>DL: DataLoader()
    Main->>DL: prepare_data(test_fold=5)
    DL->>FS: load esc50.csv
    DL->>FS: load audio (또는 cache hit)
    DL->>DL: extract_features() x N
    DL->>FS: 캐시 저장 (NPZ)
    DL-->>Main: (X_train, X_test, y_train, y_test)
    Main->>MD: ESC50Model().build(input_shape, 50)
    Main->>MD: compile(lr=0.001)
    Main->>TR: Trainer(model)
    Main->>TR: train(X_train, y_train, X_test, y_test)
    TR->>TR: get_callbacks()
    loop epochs
        TR->>MD: fit batch
        TR->>FS: ModelCheckpoint → best_model.h5
    end
    TR-->>Main: history
    Main->>TR: evaluate(X_test, y_test)
    TR-->>Main: (loss, accuracy)
    Main->>Utils: plot_training_history(history)
    Main->>Utils: save_model(model)
    Main->>Utils: save_label_classes(encoder)
    Utils->>FS: esc50_model.h5, label_classes.npy
```

---

## 5. 시퀀스 다이어그램 — 추론 요청

브라우저에서 오디오 파일을 업로드하여 결과를 받기까지의 흐름.

```mermaid
sequenceDiagram
    actor User as 사용자
    participant App as App.vue
    participant FU as FileUpload.vue
    participant API as api/client.ts
    participant Vite as Vite Dev Server
    participant FA as FastAPI Routes
    participant IE as InferenceEngine
    participant TF as TensorFlow
    participant FS as tempfile

    User->>FU: 오디오 파일 드래그&드롭
    FU-->>App: emit select(file)
    App->>App: file 저장 + audioUrl 생성
    User->>App: "Predict" 버튼 클릭
    App->>API: predict(file)
    API->>Vite: POST /api/predict (multipart)
    Vite->>FA: 프록시 → :8001
    FA->>FA: 파일 크기 검증 (≤10MB)
    FA->>FS: tempfile에 저장
    FA->>IE: predict(tmp_path)
    IE->>IE: _extract(tmp_path)
    Note right of IE: librosa.load → mel-spec (128,216) → 정규화
    IE->>TF: model.predict((1,128,216,1))
    TF-->>IE: (1, 50) softmax
    IE->>IE: top-K 정렬 + inference_ms 측정
    IE-->>FA: {top_k, inference_ms, audio_seconds, truncated}
    FA->>FS: tempfile 삭제
    FA-->>API: PredictResponse (JSON)
    API-->>App: PredictResponse
    App->>App: result 저장
    App-->>User: PredictionResult.vue 렌더 (막대그래프)
```

---

## 6. 시퀀스 다이어그램 — 서버 시작 (Lifespan)

FastAPI 앱이 부팅하면서 모델을 1회만 로드하는 과정.

```mermaid
sequenceDiagram
    actor Op as 운영자
    participant U as Uvicorn
    participant SV as server.py (lifespan)
    participant IE as InferenceEngine
    participant ST as APISettings
    participant FS as FileSystem
    participant TF as TensorFlow

    Op->>U: uvicorn api.server:app
    U->>SV: lifespan() 진입
    SV->>IE: engine.load()
    IE->>ST: 설정 로드 (.env / 기본값)
    IE->>FS: load best_model.h5
    FS-->>IE: keras.Model (SpecAugment 포함)
    IE->>FS: load label_classes.npy
    FS-->>IE: ndarray (50,)
    IE->>TF: 디바이스 감지 (GPU/CPU)
    alt warmup_on_startup
        IE->>TF: dummy predict (zero audio)
    end
    IE-->>SV: ready
    SV-->>U: yield (서비스 시작)
    Note right of U: 요청 수신 가능
    Op->>U: SIGINT
    U->>SV: lifespan 종료
    SV-->>U: cleanup
```

---

## 7. 컴포넌트 다이어그램

전체 시스템의 배포 단위와 통신 관계.

```mermaid
flowchart LR
    subgraph Browser[브라우저]
        FE[Vue 3 SPA<br/>App + FileUpload + PredictionResult]
    end

    subgraph DevServer[Vite Dev Server :5173]
        VITE[Static + HMR]
        PROXY[/api/* 프록시/]
    end

    subgraph API[FastAPI Server :8001]
        ROUTES[Routes<br/>health / classes / predict]
        ENGINE[InferenceEngine<br/>singleton]
        SETTINGS[APISettings]
    end

    subgraph Storage[로컬 파일시스템]
        H5[best_model.h5]
        NPY[label_classes.npy]
        TMP[(tempfile)]
    end

    subgraph Training[학습 파이프라인 - 오프라인]
        MAIN[main.py]
        DL[DataLoader]
        MD[ESC50Model]
        TR[Trainer]
        DS[(ESC-50 dataset)]
        CACHE[(features cache NPZ)]
    end

    FE -->|fetch /api/*| VITE
    VITE --> PROXY
    PROXY -->|HTTP| ROUTES
    ROUTES --> ENGINE
    ENGINE --> SETTINGS
    ENGINE --> H5
    ENGINE --> NPY
    ROUTES --> TMP

    MAIN --> DL
    MAIN --> MD
    MAIN --> TR
    DL --> DS
    DL <--> CACHE
    TR --> H5
    TR --> NPY
```

---

## 8. 상태 다이어그램 — 프론트엔드 추론 UI

`App.vue`가 갖는 사용자 인터랙션 상태 전이.

```mermaid
stateDiagram-v2
    [*] --> Loading_Health : onMounted
    Loading_Health --> Idle : health OK
    Loading_Health --> Idle_NoModel : model_loaded=false

    Idle --> FileSelected : onSelect(file)
    Idle_NoModel --> FileSelected : onSelect(file)

    FileSelected --> Predicting : onPredict()
    Predicting --> ShowingResult : 200 OK
    Predicting --> ShowingError : ApiException

    ShowingResult --> FileSelected : 새 파일 선택
    ShowingError --> FileSelected : 새 파일 선택
    ShowingError --> Predicting : 재시도
```

---

## 9. 활동 다이어그램 — `/api/predict` 처리

요청이 도착했을 때 라우트가 수행하는 분기 흐름.

```mermaid
flowchart TD
    A[요청 수신: POST /api/predict] --> B{모델 로드됨?}
    B -- no --> B1[503 Service Unavailable]
    B -- yes --> C{Content-Length<br/>≤ 10MB?}
    C -- no --> C1[413 Payload Too Large]
    C -- yes --> D[tempfile 생성 및 저장]
    D --> E{파일 비어있음?}
    E -- yes --> E1[400 Bad Request]
    E -- no --> F[InferenceEngine.predict tmp_path]
    F --> G{librosa 디코딩 성공?}
    G -- no --> G1[422 Unprocessable Entity]
    G -- yes --> H[mel-spectrogram 추출 + 정규화]
    H --> I[model.predict]
    I --> J[top-K 정렬 + 시간 측정]
    J --> K[PredictResponse 직렬화]
    K --> L[tempfile 삭제]
    L --> M[200 OK 반환]
    B1 --> Z[ErrorResponse]
    C1 --> Z
    E1 --> Z
    G1 --> Z
```

---

## 10. 패키지/모듈 의존 관계

백엔드 모듈 간 import 관계 요약.

```mermaid
flowchart TB
    config[config.py]
    utils[utils.py]
    data_loader[data_loader.py]
    model[model.py]
    trainer[trainer.py]
    predictor[predictor.py]
    main[main.py]

    server[api/server.py]
    routes[api/routes.py]
    inference[api/inference.py]
    schemas[api/schemas.py]
    settings[api/settings.py]

    data_loader --> config
    model --> config
    trainer --> config
    predictor --> data_loader
    utils --> config
    utils --> model
    main --> config
    main --> data_loader
    main --> model
    main --> trainer
    main --> utils

    settings --> config
    inference --> settings
    inference --> config
    inference --> model
    routes --> inference
    routes --> schemas
    routes --> settings
    server --> routes
    server --> inference
    server --> schemas
```
