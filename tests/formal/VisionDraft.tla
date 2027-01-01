----------------------- MODULE VisionDraft -----------------------
EXTENDS Naturals
CONSTANT Fault
VARIABLES route, phase, draft, protected
vars == <<route, phase, draft, protected>>

\* A resident draft, non-strict model, one image request. Transfer and
\* cancellation before the decoder are checked separately in VisionSwap.
Init == route = "none" /\ phase = "ready" /\ draft = TRUE /\ protected = FALSE
Enter(r) == /\ phase = "ready" /\ route' = r /\ phase' = "admission"
            /\ protected' = (Fault # r) /\ UNCHANGED draft
Scheduled == Enter("http")
Direct == Enter("direct")
Single == Enter("single")

\* A low reading that persists after trim. Include later reservation growth.
Pressure == /\ phase \in {"admission","running"}
            /\ phase' = IF protected THEN "refused" ELSE "shed"
            /\ draft' = (draft /\ protected) /\ UNCHANGED <<route,protected>>
Admit == /\ phase = "admission" /\ phase' = "running" /\ UNCHANGED <<route,draft,protected>>
FirstSlow == /\ phase = "running" /\ route = "single"
             /\ phase' = "slow" /\ UNCHANGED <<route,draft,protected>>
SecondSlow == /\ phase = "slow"
              /\ IF protected /\ Fault # "latency"
                 THEN /\ phase' = "recheck" /\ UNCHANGED draft
                 ELSE /\ phase' = "watchdog" /\ draft' = FALSE
              /\ UNCHANGED <<route,protected>>
Enough == /\ phase = "recheck" /\ phase' = "running" /\ UNCHANGED <<route,draft,protected>>
Low == /\ phase = "recheck" /\ phase' = "refused" /\ UNCHANGED <<route,draft,protected>>
Complete == /\ phase \in {"running","slow"} /\ phase' = "done" /\ UNCHANGED <<route,draft,protected>>
Stop == /\ phase \in {"done","shed","watchdog","refused"} /\ UNCHANGED vars
Next == Scheduled \/ Direct \/ Single \/ Pressure \/ Admit \/ FirstSlow \/ SecondSlow
        \/ Enough \/ Low \/ Complete \/ Stop
HttpProtected == route # "http" \/ draft
DirectProtected == route # "direct" \/ draft
SoloPressure == route # "single" \/ phase # "shed" \/ draft
SoloWatchdog == phase # "watchdog" \/ draft
AlwaysResident == draft
=================================================================
