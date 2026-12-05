use std::{
    mem::DropGuard,
    ops::DerefMut,
    process::{Child, Command},
};

pub fn spawn(command: &mut Command) -> impl DerefMut<Target = Child> + use<> {
    DropGuard::new(command.spawn().unwrap(), |mut child| {
        let _ = child.kill();
        let _ = child.wait();
    })
}
