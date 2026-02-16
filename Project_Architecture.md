
# System Architecture

## High-Level Architecture

```mermaid
graph TD
    User[User / ID System] -->|Uploads Documents| API[API Interface]
    API -->|Validation| Engine[Verification Engine]
    
    subgraph "Core Core Logic"
        Engine -->|1. Extract| DocProc[Document Processor]
        Engine -->|2. Analyze| FacePipe[Face Analysis Pipeline]
        Engine -->|3. Validate| Compliance[Compliance Engine]
        Engine -->|4. Forensics| Forensics[Forensics Module]
    end
    
    subgraph "Face Analysis Pipeline"
        FacePipe -->|Load| ImageLoader
        FacePipe -->|Pre-Process| Enhancer[Image Enhancer via CLAHE]
        FacePipe -->|Quality Gate| QualCheck[Quality Assurance]
        FacePipe -->|Liveness| LiveCheck[Liveness Detector]
        FacePipe -->|Embed| Council[Council of Models]
        
        Council -->|Vote| Consensus[Consensus Engine]
    end
    
    Consensus -->|Verdict| Compliance
    Forensics -->|Report| Compliance
    
    Compliance -->|Final Report| Output[JSON/PDF Output]
```

## Component Diagram (Upscaled Architecture)

This diagram illustrates the modular "Enterprise" structure vs the old wrapper style.

```mermaid
classDiagram
    class VerificationEngine {
        +process_applicant(Applicant)
        +generate_report()
    }

    class AppConfig {
        +force_reload()
        +get_thresholds()
    }

    class FaceAnalyzer {
        -liveness_detector: ILivenessDetector
        -quality_gate: IQualityGate
        -enhancer: IEnhancer
        -models: List[FaceModel]
        +get_face_embeddings()
        +verify_embeddings()
    }

    class QualityGate {
        +check_resolution()
        +check_blur()
        +check_exposure()
    }

    class LivenessDetector {
        +check_texture()
        +check_frequency()
    }

    class ImageEnhancer {
        +apply_clahe()
        +adjust_gamma()
    }

    class RotationHandler {
        +find_best_rotation()
    }

    VerificationEngine --> FaceAnalyzer
    VerificationEngine --> AppConfig
    
    FaceAnalyzer --> QualityGate : Validates Input
    FaceAnalyzer --> LivenessDetector : Checks Spoofing
    FaceAnalyzer --> ImageEnhancer : Prepares Image
    FaceAnalyzer --> RotationHandler : Fixes Orientation
```

## Data Flow (Verification)

```mermaid
sequenceDiagram
    participant Engine as VerificationEngine
    participant Analyzer as FaceAnalyzer
    participant Quality as QualityGate
    participant DeepFace as Council of Models
    
    Engine->>Analyzer: get_face_embeddings(image_path)
    Analyzer->>Analyzer: RotationHandler.find_best_rotation()
    Analyzer->>Analyzer: ImageEnhancer.apply_clahe()
    Analyzer->>DeepFace: extract_faces()
    DeepFace-->>Analyzer: Detected Faces (Raw)
    
    loop For Each Face
        Analyzer->>Quality: check_quality(face_crop)
        alt Passed Quality
            Analyzer->>Analyzer: LivenessDetector.check()
            Analyzer->>DeepFace: represent(model_i) for i in models
            DeepFace-->>Analyzer: Embeddings
        else Failed Quality
            Analyzer-->>Engine: Log Warning / Skip
        end
    end
    
    Analyzer-->>Engine: List[FaceResults]
```
