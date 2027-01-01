------------------------ MODULE VisionSwap ------------------------
EXTENDS Naturals
CONSTANT Fault
VARIABLES phase, ram, graph, vk, dirty, cancelled, tickets
vars == <<phase,ram,graph,vk,dirty,cancelled,tickets>>
Init == /\ phase = "queued" /\ ram = 0 /\ graph = TRUE /\ vk = FALSE
        /\ dirty = FALSE /\ cancelled = FALSE /\ tickets \in 0..2
FinishText == /\ phase="queued" /\ tickets>0 /\ tickets'=tickets-1
              /\ UNCHANGED <<phase,ram,graph,vk,dirty,cancelled>>
Start == /\ phase="queued" /\ tickets=0 /\ phase'="probe"
         /\ UNCHANGED <<ram,graph,vk,dirty,cancelled,tickets>>
Hit == /\ phase="probe" /\ phase'="ready"
       /\ UNCHANGED <<ram,graph,vk,dirty,cancelled,tickets>>
Fence == /\ phase="probe" /\ phase'="copy" /\ graph'=(Fault="stale")
         /\ UNCHANGED <<ram,vk,dirty,cancelled,tickets>>
Copy == /\ phase="copy" /\ ram<2 /\ ram'=ram+1 /\ dirty'=TRUE
        /\ UNCHANGED <<phase,graph,vk,cancelled,tickets>>
Activate == /\ (phase="probe" \/ (phase="copy" /\ ram=2))
            /\ phase'="encoder" /\ vk'=TRUE
            /\ UNCHANGED <<ram,graph,dirty,cancelled,tickets>>
Disconnect == /\ phase \in {"copy","encoder"} /\ ~cancelled /\ cancelled'=TRUE
              /\ UNCHANGED <<phase,ram,graph,vk,dirty,tickets>>
Abort == /\ phase \in {"probe","copy","encoder"} /\ phase'="return"
         /\ cancelled'=TRUE /\ vk'=FALSE /\ UNCHANGED <<ram,graph,dirty,tickets>>
Encode == /\ phase="encoder" /\ phase'="return" /\ vk'=(Fault="leak")
          /\ UNCHANGED <<ram,graph,dirty,cancelled,tickets>>
Restore == /\ phase="return" /\ ram>0 /\ ram'=ram-1
           /\ UNCHANGED <<phase,graph,vk,dirty,cancelled,tickets>>
FailRestore == /\ phase="return" /\ ram>0 /\ phase'="blocked" /\ cancelled'=TRUE
               /\ UNCHANGED <<ram,graph,vk,dirty,tickets>>
Retry == /\ phase="blocked" /\ phase'=IF Fault="bypass" THEN "ready" ELSE "return"
         /\ UNCHANGED <<ram,graph,vk,dirty,cancelled,tickets>>
Release == /\ phase="return" /\ ram=0
           /\ phase'=IF cancelled THEN "stopped" ELSE "ready"
           /\ UNCHANGED <<ram,graph,vk,dirty,cancelled,tickets>>
Launch == /\ phase="ready" /\ phase'="decoding" /\ graph'=TRUE /\ dirty'=FALSE
          /\ UNCHANGED <<ram,vk,cancelled,tickets>>
End == /\ phase \in {"stopped","decoding"} /\ UNCHANGED vars
Next == FinishText \/ Start \/ Hit \/ Fence \/ Copy \/ Activate \/ Disconnect
        \/ Abort \/ Encode \/ Restore \/ FailRestore \/ Retry \/ Release \/ Launch \/ End
Exclusive == phase="queued" \/ tickets=0
ValidGraphs == ~(dirty /\ graph)
ReleaseBeforeRestore == ~vk \/ phase="encoder"
NoPartialDecoder == phase \notin {"ready","decoding","stopped"} \/ ram=0
NoCancelledDecode == phase # "decoding" \/ ~cancelled
BackupOwned == ram \in 0..2 /\ (ram=0 \/ phase \in {"copy","encoder","return","blocked"})
====================================================================
