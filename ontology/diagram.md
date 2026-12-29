# Counselling Support Ontology

All entities in this diagram represent the supplied KDU student handbook FAQ knowledge. The Sri Lankan national crisis contacts are documented separately and are not represented as General Sir John Kotelawala Defence University instances.

```mermaid
classDiagram
    class StudentConcern
    class AcademicConcern
    class WellbeingConcern
    class FinancialConcern
    class AdjustmentConcern
    class Student
    class SupportResource
    class GuidanceDocument
    class ReferralService

    StudentConcern <|-- AcademicConcern
    StudentConcern <|-- WellbeingConcern
    StudentConcern <|-- FinancialConcern
    StudentConcern <|-- AdjustmentConcern
    SupportResource <|-- GuidanceDocument
    SupportResource <|-- ReferralService

    Student --> StudentConcern : hasConcern
    StudentConcern --> SupportResource : supportedBy
    StudentConcern --> SupportResource : recommendsResource
    StudentConcern --> ReferralService : requiresReferral
    StudentConcern --> StudentConcern : relatedTo
    StudentConcern --> GuidanceDocument : describedIn
```

Each concern has a stable `concernId`, a human-readable label, and one or more `skos:altLabel` values. Each guide is represented as a `GuidanceDocument` with a stable `documentId` and `applicableConcern` value. The ontology links the concern back to the corresponding document with `describedIn`, which is checked by the tests.

`requiresReferral` routes a crisis concern to the fixed safety response. `recommendsResource` adds national helplines (not KDU services) to stress answers. `relatedTo` pulls in linked rules, for example attendance for examinations, and grading for degree classes.